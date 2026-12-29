#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import cosine_score, normalize_ions


def score_candidates(data_path, manifest_path, spectra_path, checkpoint_id):
    source = {
        row["spectrum_id"]: row
        for row in json.loads(Path(data_path).read_text(encoding="ascii"))
    }
    manifest = pd.read_csv(manifest_path, sep="\t")
    spectra = np.load(spectra_path, allow_pickle=True)
    predicted = dict(zip(spectra["candidate_id"], spectra["prediction"]))
    rows = []
    for item in manifest.to_dict(orient="records"):
        sid = item["spectrum_id"]
        experimental = normalize_ions(source[sid]["ions"])
        score = cosine_score(predicted[item["candidate_id"]], experimental)
        rows.append(
            {
                "spectrum_id": sid,
                "checkpoint_id": checkpoint_id,
                "method": "DeepFLR",
                "candidate_sites": item["candidate_sites"],
                "modified_sequence": item["modified_sequence"],
                "raw_score": score,
                "score_type": "native_36_channel_cosine",
                "rank": 0,
                "status": "success" if np.isfinite(score) else "failed",
                "reason_code": "" if np.isfinite(score) else "NONFINITE_SCORE",
            }
        )
    frame = pd.DataFrame(rows)
    frame["rank"] = frame.groupby("spectrum_id")["raw_score"].rank(
        method="min", ascending=False
    ).astype("Int64")
    return frame


def summarize(scored):
    rows = []
    for sid, group in scored.groupby("spectrum_id", sort=False):
        successful = group[group["status"] == "success"]
        if successful.empty:
            rows.append(
                {
                    "spectrum_id": sid,
                    "checkpoint_id": group.iloc[0]["checkpoint_id"],
                    "method": "DeepFLR",
                    "predicted_sites": "",
                    "top_score": np.nan,
                    "native_confidence": np.nan,
                    "status": "failed",
                    "reason_code": "NO_SUCCESSFUL_CANDIDATE",
                }
            )
            continue
        top_score = successful["raw_score"].max()
        winners = successful[np.isclose(successful["raw_score"], top_score, atol=1e-12)]
        status = "success" if len(winners) == 1 else "ambiguous"
        ordered = successful.sort_values("raw_score", ascending=False)
        second = ordered.iloc[1]["raw_score"] if len(ordered) > 1 else np.nan
        rows.append(
            {
                "spectrum_id": sid,
                "checkpoint_id": group.iloc[0]["checkpoint_id"],
                "method": "DeepFLR",
                "predicted_sites": ";".join(winners["candidate_sites"].astype(str)),
                "top_score": top_score,
                "native_confidence": top_score - second if np.isfinite(second) else np.nan,
                "status": status,
                "reason_code": "" if status == "success" else "TIED_TOP_SCORE",
            }
        )
    return pd.DataFrame(rows)


def evaluate(summary, truth_path, total_input):
    truth = pd.read_csv(truth_path, sep="\t")
    truth = truth[truth["spectrum_id"].isin(set(summary["spectrum_id"]))].copy()
    merged = truth.merge(summary, on="spectrum_id", how="left")
    merged["correct"] = (
        merged["truth_status"].eq("unique")
        & merged["status"].eq("success")
        & merged["true_sites"].astype(str).eq(merged["predicted_sites"].astype(str))
    )
    eligible = merged[merged["truth_status"] == "unique"]
    metrics = pd.DataFrame(
        [
            ("input_psms", total_input),
            ("scored_psms", int(summary["status"].isin(["success", "ambiguous"]).sum())),
            ("success", int((summary["status"] == "success").sum())),
            ("ambiguous_tie", int((summary["status"] == "ambiguous").sum())),
            ("failed", int((summary["status"] == "failed").sum())),
            ("unique_truth_evaluated", len(eligible)),
            ("top1_correct", int(eligible["correct"].sum())),
            ("top1_accuracy", float(eligible["correct"].mean()) if len(eligible) else np.nan),
            ("coverage", float(len(summary) / total_input) if total_input else np.nan),
        ],
        columns=["metric", "value"],
    )
    return merged, metrics


def main():
    parser = argparse.ArgumentParser(description="Score DeepFLR candidates against original scans")
    parser.add_argument("--data", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--candidate-spectra", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    source = json.loads(Path(args.data).read_text(encoding="ascii"))
    scored = score_candidates(
        args.data, args.candidate_manifest, args.candidate_spectra, args.checkpoint_id
    )
    summary = summarize(scored)
    per_psm, metrics = evaluate(summary, args.truth, len(source))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output / "candidate_predictions.tsv", sep="\t", index=False)
    summary.to_csv(output / "prediction_summary.tsv", sep="\t", index=False)
    per_psm.to_csv(output / "pilot_eval_per_psm.tsv", sep="\t", index=False)
    metrics.to_csv(output / "pilot_eval.tsv", sep="\t", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
