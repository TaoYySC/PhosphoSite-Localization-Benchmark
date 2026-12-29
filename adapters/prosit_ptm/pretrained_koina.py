#!/usr/bin/env python3
"""Evaluate released Prosit PTM Koina models on frozen localization candidates.

This adapter deliberately keeps the benchmark PSM cohort fixed.  Koina is used
only to predict candidate spectra and iRT values; it does not run Percolator or
filter PSMs.  The pure pretrained comparison is the intensity-only score.  A
second, explicitly reported variant combines intensity with a train-split-only
linear iRT calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


DEFAULT_SERVER = "https://koina.wilhelmlab.org/v2/models"
DEFAULT_INTENSITY_MODEL = "Prosit_2025_intensity_40PTM"
DEFAULT_IRT_MODEL = "Prosit_2025_irt_40PTM"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def spectral_angle(observed: np.ndarray, predicted: np.ndarray) -> float:
    valid = (observed >= 0) & np.isfinite(observed) & np.isfinite(predicted)
    left = observed[valid].astype(np.float64)
    right = predicted[valid].astype(np.float64)
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0 or right_norm == 0:
        return 0.0
    cosine = float(np.clip(np.dot(left, right) / (left_norm * right_norm), -1.0, 1.0))
    return float(1.0 - 2.0 * np.arccos(cosine) / np.pi)


def load_npz_cache(path: Path, value_name: str) -> dict:
    if not path.is_file():
        return {}
    data = np.load(path, allow_pickle=True)
    keys = [str(value) for value in data["key"]]
    values = data[value_name]
    return {key: values[index] for index, key in enumerate(keys)}


def save_npz_cache(path: Path, cache: dict, value_name: str, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    values = np.asarray([cache[key] for key in keys], dtype=dtype)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, key=np.asarray(keys, dtype=object), **{value_name: values})
    temporary.replace(path)


def infer_request(server: str, model: str, inputs: list[dict], timeout: int, retries: int) -> dict:
    url = f"{server.rstrip('/')}/{model}/infer"
    payload = {"id": f"pxd000138-{model}", "inputs": inputs}
    error = None
    for attempt in range(retries):
        try:
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            error = exc
            if attempt + 1 < retries:
                time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"Koina request failed after {retries} attempts: {error}")


def output_by_name(payload: dict, name: str) -> np.ndarray:
    for output in payload.get("outputs", []):
        if output.get("name") == name:
            return np.asarray(output["data"])
    raise KeyError(f"Koina output {name!r} not found")


def intensity_key(sequence: str, charge: int) -> str:
    return f"{sequence}\t{int(charge)}"


def predict_intensities(args, pairs: list[tuple[str, int]], cache: dict) -> dict:
    pending = [(sequence, charge) for sequence, charge in pairs if intensity_key(sequence, charge) not in cache]
    total_batches = int(math.ceil(len(pending) / args.batch_size)) if pending else 0
    for batch_index, start in enumerate(range(0, len(pending), args.batch_size), 1):
        batch = pending[start : start + args.batch_size]
        sequences = [sequence for sequence, _ in batch]
        charges = [int(charge) for _, charge in batch]
        payload = infer_request(
            args.server,
            args.intensity_model,
            [
                {"name": "peptide_sequences", "shape": [len(batch), 1], "datatype": "BYTES", "data": sequences},
                {"name": "precursor_charges", "shape": [len(batch), 1], "datatype": "INT32", "data": charges},
                {"name": "collision_energies", "shape": [len(batch), 1], "datatype": "FP32", "data": [float(args.collision_energy)] * len(batch)},
                {"name": "fragmentation_types", "shape": [len(batch), 1], "datatype": "BYTES", "data": ["HCD"] * len(batch)},
            ],
            args.timeout,
            args.retries,
        )
        predictions = output_by_name(payload, "intensities").astype(np.float32).reshape(len(batch), 174)
        for (sequence, charge), prediction in zip(batch, predictions):
            cache[intensity_key(sequence, charge)] = prediction
        if batch_index % args.checkpoint_every == 0 or batch_index == total_batches:
            save_npz_cache(Path(args.cache_dir) / "intensity_cache.npz", cache, "intensity", np.float32)
        print(json.dumps({"stage": "intensity", "batch": batch_index, "batches": total_batches, "cached": len(cache)}), flush=True)
    return cache


def predict_irt(args, sequences: list[str], cache: dict) -> dict:
    pending = [sequence for sequence in sequences if sequence not in cache]
    total_batches = int(math.ceil(len(pending) / args.batch_size)) if pending else 0
    for batch_index, start in enumerate(range(0, len(pending), args.batch_size), 1):
        batch = pending[start : start + args.batch_size]
        payload = infer_request(
            args.server,
            args.irt_model,
            [{"name": "peptide_sequences", "shape": [len(batch), 1], "datatype": "BYTES", "data": batch}],
            args.timeout,
            args.retries,
        )
        predictions = output_by_name(payload, "irt").astype(np.float32).reshape(len(batch))
        for sequence, prediction in zip(batch, predictions):
            cache[sequence] = float(prediction)
        if batch_index % args.checkpoint_every == 0 or batch_index == total_batches:
            save_npz_cache(Path(args.cache_dir) / "irt_cache.npz", cache, "irt", np.float32)
        print(json.dumps({"stage": "irt", "batch": batch_index, "batches": total_batches, "cached": len(cache)}), flush=True)
    return cache


def load_observed(package: Path, rows: list[dict]) -> dict[str, np.ndarray]:
    by_run = defaultdict(list)
    for row in rows:
        by_run[str(row["run_id"])].append(row)
    observed = {}
    for run_id, run_rows in by_run.items():
        archive = np.load(package / "native/candidate_ions" / run_id / "candidate_ions.npz", allow_pickle=True)
        lookup = {str(value): index for index, value in enumerate(archive["candidate_id"])}
        values = archive["prosit_values"]
        for row in run_rows:
            observed[row["candidate_id"]] = np.asarray(values[lookup[row["candidate_id"]]], dtype=np.float32)
    return observed


def fit_calibration(x: np.ndarray, y: np.ndarray) -> dict:
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite].astype(np.float64)
    y = y[finite].astype(np.float64)
    if len(x) < 20 or np.std(x) == 0:
        return {"slope": 1.0, "intercept": float(np.median(y - x)) if len(x) else 0.0, "sigma": 5.0, "n": int(len(x))}
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    sigma = max(0.5, 1.4826 * mad)
    return {"slope": float(slope), "intercept": float(intercept), "sigma": float(sigma), "n": int(len(x))}


def summarize(scored: pd.DataFrame, psm: pd.DataFrame, split: str, score_column: str) -> pd.DataFrame:
    psm_by_id = psm.set_index("spectrum_id").to_dict(orient="index")
    summaries = []
    for spectrum_id, group in scored.groupby("spectrum_id", sort=False):
        ordered = group.sort_values([score_column, "candidate_sites"], ascending=[False, True])
        top = float(ordered.iloc[0][score_column])
        winners = ordered[np.isclose(ordered[score_column].astype(float), top, atol=1e-12)]
        runner = float(ordered.iloc[len(winners)][score_column]) if len(winners) < len(ordered) else np.nan
        truth_value = psm_by_id[spectrum_id].get("truth_sites", "")
        truth = "" if pd.isna(truth_value) else str(truth_value)
        summaries.append(
            {
                "spectrum_id": spectrum_id,
                "split": split,
                "predicted_sites": ";".join(winners["candidate_sites"].astype(str)),
                "truth_sites": truth,
                "top_score": top,
                "runner_up_score": runner,
                "score_margin": top - runner if np.isfinite(runner) else np.nan,
                "tie_count": len(winners),
                "truth_match": (
                    any(str(value) == truth for value in winners["candidate_sites"])
                    if truth
                    else None
                ),
                "candidate_count": len(ordered),
                "charge": int(psm_by_id[spectrum_id]["charge"]),
                "peptide_length": len(psm_by_id[spectrum_id]["peptide_sequence"]),
                "candidate_STY_count": int(psm_by_id[spectrum_id]["candidate_count"]),
            }
        )
    return pd.DataFrame(summaries)


def metric_block(summary: pd.DataFrame) -> dict:
    return {
        "scored_psms": int(len(summary)),
        "top1_accuracy": (
            float(summary["truth_match"].dropna().astype(bool).mean())
            if len(summary) and summary["truth_match"].notna().any()
            else None
        ),
        "mean_score_margin": float(summary["score_margin"].mean()) if len(summary) else 0.0,
    }


def evaluate(args) -> None:
    if args.strict_zero_shot and args.primary_score != "intensity":
        raise ValueError("strict zero-shot requires --primary-score intensity")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir or output / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir = str(cache_dir)

    candidates = pd.read_csv(args.candidate_manifest, sep="\t")
    psm_all = pd.read_csv(args.benchmark_psm, sep="\t")
    selected_psm = (
        psm_all.copy()
        if args.split == "all"
        else psm_all[psm_all["split"] == args.split].copy()
    )
    selected = set(selected_psm["spectrum_id"])
    selected_candidates = candidates[candidates["spectrum_id"].isin(selected)].copy()

    intensity_pairs = sorted(
        set(
            zip(
                selected_candidates["modified_sequence_proforma"].astype(str),
                selected_candidates["charge"].astype(int),
            )
        )
    )
    intensity_cache = load_npz_cache(cache_dir / "intensity_cache.npz", "intensity")
    intensity_cache = predict_intensities(args, intensity_pairs, intensity_cache)

    irt_cache = {}
    global_calibration = None
    calibrations = {}
    if not args.strict_zero_shot:
        train_truth = candidates[
            (candidates["split"] == args.calibration_split)
            & candidates["is_truth"].astype(bool)
        ].copy()
        irt_sequences = sorted(
            set(selected_candidates["modified_sequence_proforma"].astype(str))
            | set(train_truth["modified_sequence_proforma"].astype(str))
        )
        irt_cache = load_npz_cache(cache_dir / "irt_cache.npz", "irt")
        irt_cache = predict_irt(args, irt_sequences, irt_cache)

        # This legacy secondary mode is intentionally unavailable in strict
        # zero-shot runs because it selects truth candidates for RT calibration.
        psm_columns = psm_all[["spectrum_id", "retention_time_min"]]
        train_truth = train_truth.merge(
            psm_columns, on="spectrum_id", how="left", validate="many_to_one"
        )
        train_truth["predicted_irt"] = train_truth["modified_sequence_proforma"].map(
            irt_cache
        )
        global_calibration = fit_calibration(
            train_truth["predicted_irt"].to_numpy(),
            train_truth["retention_time_min"].to_numpy(),
        )
        for run_id, group in train_truth.groupby("run_id"):
            calibration = fit_calibration(
                group["predicted_irt"].to_numpy(),
                group["retention_time_min"].to_numpy(),
            )
            calibrations[str(run_id)] = (
                calibration if calibration["n"] >= 20 else global_calibration
            )
        write_json(
            output / "irt_calibration.json",
            {"global": global_calibration, "runs": calibrations},
        )
    else:
        write_json(
            output / "irt_calibration_disabled.json",
            {
                "strict_zero_shot": True,
                "calibration_performed": False,
                "benchmark_truth_candidates_read_for_calibration": False,
                "irt_model_used_for_scoring": False,
            },
        )

    rows = selected_candidates.to_dict(orient="records")
    observed = load_observed(Path(args.package), rows)
    psm_lookup = selected_psm.set_index("spectrum_id").to_dict(orient="index")
    scored_rows = []
    for row in rows:
        sequence = str(row["modified_sequence_proforma"])
        charge = int(row["charge"])
        fii = spectral_angle(observed[row["candidate_id"]], intensity_cache[intensity_key(sequence, charge)])
        scored_row = {
            "candidate_id": row["candidate_id"],
            "spectrum_id": row["spectrum_id"],
            "split": row["split"],
            "candidate_sites": row["candidate_sites"],
            "modified_sequence_proforma": sequence,
            "intensity_score": fii,
            "score": fii,
        }
        if not args.strict_zero_shot:
            calibration = calibrations.get(str(row["run_id"]), global_calibration)
            predicted_rt = (
                calibration["slope"] * float(irt_cache[sequence])
                + calibration["intercept"]
            )
            rt_error = (
                float(psm_lookup[row["spectrum_id"]]["retention_time_min"])
                - predicted_rt
            )
            irt_agreement = float(
                np.exp(-0.5 * (rt_error / calibration["sigma"]) ** 2)
            )
            scored_row.update(
                {
                    "predicted_irt": float(irt_cache[sequence]),
                    "predicted_rt_min": predicted_rt,
                    "observed_rt_min": float(
                        psm_lookup[row["spectrum_id"]]["retention_time_min"]
                    ),
                    "rt_error_min": rt_error,
                    "irt_agreement": irt_agreement,
                    "combined_score": fii * irt_agreement,
                    "score": (
                        fii
                        if args.primary_score == "intensity"
                        else fii * irt_agreement
                    ),
                }
            )
        scored_rows.append(scored_row)
    scored = pd.DataFrame(scored_rows)
    scored.to_csv(output / "candidate_scores.tsv", sep="\t", index=False)

    intensity_summary = summarize(scored, selected_psm, args.split, "intensity_score")
    primary_summary = intensity_summary
    primary_summary.to_csv(output / "localization_summary.tsv", sep="\t", index=False)
    intensity_summary.to_csv(output / "localization_summary_intensity.tsv", sep="\t", index=False)
    variants = {"intensity_only_zero_shot": metric_block(intensity_summary)}
    if not args.strict_zero_shot:
        irt_summary = summarize(scored, selected_psm, args.split, "irt_agreement")
        combined_summary = summarize(scored, selected_psm, args.split, "combined_score")
        primary_summary = (
            intensity_summary if args.primary_score == "intensity" else combined_summary
        )
        primary_summary.to_csv(output / "localization_summary.tsv", sep="\t", index=False)
        irt_summary.to_csv(output / "localization_summary_irt.tsv", sep="\t", index=False)
        combined_summary.to_csv(
            output / "localization_summary_intensity_irt.tsv", sep="\t", index=False
        )
        variants.update(
            {
                "irt_only_train_calibrated": metric_block(irt_summary),
                "intensity_times_irt_train_calibrated": metric_block(combined_summary),
            }
        )

    model_metadata = {}
    for label, model in (("intensity", args.intensity_model), ("irt", args.irt_model)):
        response = requests.get(f"{args.server.rstrip('/')}/{model}", timeout=args.timeout)
        response.raise_for_status()
        model_metadata[label] = response.json()
    metrics = {
        "method": "Prosit-PTM-pretrained-40PTM-FII" if args.primary_score == "intensity" else "Prosit-PTM-pretrained-40PTM-FII-iRT",
        "split": args.split,
        "input_psms": int(len(selected_psm)),
        "candidate_count": int(len(scored)),
        "coverage": float(len(primary_summary) / len(selected_psm)) if len(selected_psm) else 0.0,
        "primary_score": args.primary_score,
        "strict_zero_shot": bool(args.strict_zero_shot),
        "variants": variants,
        "models": model_metadata,
        "collision_energy": float(args.collision_energy),
        "fragmentation_type": "HCD",
        "checkpoint_accessed_utc": datetime.now(timezone.utc).isoformat(),
        "truth_source": (
            "benchmark ground truth used only for final evaluation"
            if len(primary_summary) and primary_summary["truth_match"].notna().any()
            else "not_loaded_during_inference"
        ),
        "training_truth_use": (
            False
            if args.strict_zero_shot
            else "train-split truth candidates used only to fit per-run linear iRT-to-RT calibration"
        ),
        "irt_calibration_performed": not args.strict_zero_shot,
        "irt_model_used_for_scoring": not args.strict_zero_shot,
        "cohort_filtering": False,
        "percolator_used": False,
        "ptm2_correction": "Prosit_2025_*_ptm2 does not encode UNIMOD:21; the released 40PTM intensity and iRT models are used instead",
    }
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--benchmark-psm", required=True)
    parser.add_argument("--package", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--intensity-model", default=DEFAULT_INTENSITY_MODEL)
    parser.add_argument("--irt-model", default=DEFAULT_IRT_MODEL)
    parser.add_argument("--collision-energy", type=float, default=40.0)
    parser.add_argument(
        "--split", choices=["train", "validation", "holdout", "all"], default="holdout"
    )
    parser.add_argument("--calibration-split", choices=["train", "validation"], default="train")
    parser.add_argument("--primary-score", choices=["intensity", "combined"], default="intensity")
    parser.add_argument(
        "--strict-zero-shot",
        action="store_true",
        help="Use intensity only and never read truth candidates for iRT/RT calibration.",
    )
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=5)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
