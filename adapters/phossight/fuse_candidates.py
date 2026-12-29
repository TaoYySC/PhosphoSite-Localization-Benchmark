#!/usr/bin/env python3
"""Apply the published PhosSight-DDA candidate fusion formula."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(scored: pd.DataFrame, psm: pd.DataFrame, split: str) -> pd.DataFrame:
    psm_by_id = psm.set_index("spectrum_id").to_dict(orient="index")
    rows = []
    for spectrum_id, group in scored.groupby("spectrum_id", sort=False):
        ordered = group.sort_values(["score", "candidate_sites"], ascending=[False, True])
        top = float(ordered.iloc[0]["score"])
        winners = ordered[np.isclose(ordered["score"].astype(float), top, atol=1e-12)]
        runner = float(ordered.iloc[len(winners)]["score"]) if len(winners) < len(ordered) else np.nan
        truth_value = psm_by_id[spectrum_id].get("truth_sites", "")
        truth = "" if pd.isna(truth_value) else str(truth_value)
        rows.append(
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
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phosphors-candidates", required=True)
    parser.add_argument("--phosdetect-candidates", required=True)
    parser.add_argument("--autort-candidates")
    parser.add_argument("--pdeep-candidates")
    parser.add_argument("--benchmark-psm", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--split", default="holdout", choices=["train", "validation", "holdout", "all"]
    )
    parser.add_argument("--phosdetect-provenance", default="official_pretrained_frozen")
    parser.add_argument("--autort-provenance", default="official_pretrained_frozen")
    parser.add_argument("--pdeep-provenance", default="official_pretrained_frozen")
    args = parser.parse_args()

    phosphors = pd.read_csv(args.phosphors_candidates, sep="\t")
    detect = pd.read_csv(args.phosdetect_candidates, sep="\t")
    psm = pd.read_csv(args.benchmark_psm, sep="\t")
    if args.split != "all":
        psm = psm[psm["split"] == args.split].copy()
    selected = set(psm["spectrum_id"])
    phosphors = phosphors[phosphors["spectrum_id"].isin(selected)][
        ["spectrum_id", "candidate_sites", "raw_score", "isoform_probability"]
    ].copy()
    detect = detect[detect["spectrum_id"].isin(selected)][
        ["candidate_id", "spectrum_id", "candidate_sites", "score"]
    ].rename(columns={"score": "detectability"})
    scored = phosphors.merge(
        detect,
        on=["spectrum_id", "candidate_sites"],
        how="inner",
        validate="one_to_one",
    )
    expected = int(sum(psm["candidate_count"].astype(int)))
    if len(scored) != expected:
        raise ValueError(f"candidate join lost rows: expected {expected}, observed {len(scored)}")

    component_ratios = []

    def add_ratio(value_column: str, ratio_column: str) -> None:
        maximum_column = f"max_{value_column}"
        scored[maximum_column] = scored.groupby("spectrum_id")[value_column].transform("max")
        scored[ratio_column] = np.divide(
            scored[value_column].astype(float),
            scored[maximum_column].astype(float),
            out=np.zeros(len(scored), dtype=float),
            where=scored[maximum_column].to_numpy(dtype=float) > 0,
        )
        component_ratios.append(ratio_column)

    add_ratio("detectability", "detectability_ratio")

    if args.autort_candidates:
        autort = pd.read_csv(args.autort_candidates, sep="\t")[[
            "candidate_id", "spectrum_id", "candidate_sites", "observed_rt_min", "predicted_rt_min", "rt_ratio"
        ]]
        scored = scored.merge(
            autort,
            on=["candidate_id", "spectrum_id", "candidate_sites"],
            how="inner",
            validate="one_to_one",
        )
        if len(scored) != expected:
            raise ValueError(f"AutoRT join lost rows: expected {expected}, observed {len(scored)}")
        add_ratio("rt_ratio", "normalized_rt_ratio")

    if args.pdeep_candidates:
        pdeep = pd.read_csv(args.pdeep_candidates, sep="\t")[[
            "candidate_id", "spectrum_id", "candidate_sites", "entropy"
        ]]
        scored = scored.merge(
            pdeep,
            on=["candidate_id", "spectrum_id", "candidate_sites"],
            how="inner",
            validate="one_to_one",
        )
        if len(scored) != expected:
            raise ValueError(f"pDeep3 join lost rows: expected {expected}, observed {len(scored)}")
        scored["entropy"] = pd.to_numeric(scored["entropy"], errors="coerce").fillna(0.0).clip(lower=0.0)
        add_ratio("entropy", "entropy_ratio")

    scored["combined_score_raw"] = scored["raw_score"].astype(float)
    for ratio_column in component_ratios:
        scored["combined_score_raw"] *= scored[ratio_column].astype(float)
    group_max = scored.groupby("spectrum_id")["combined_score_raw"].transform("max")
    scored["probability_unnormalized"] = np.power(10.0, (scored["combined_score_raw"] - group_max) / 10.0)
    group_sum = scored.groupby("spectrum_id")["probability_unnormalized"].transform("sum")
    scored["score"] = scored["probability_unnormalized"] / group_sum
    scored["split"] = args.split

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output / "candidate_scores.tsv", sep="\t", index=False)
    summary = summarize(scored, psm, args.split)
    summary.to_csv(output / "localization_summary.tsv", sep="\t", index=False)
    missing_components = []
    if not args.autort_candidates:
        missing_components.append("AutoRT")
    if not args.pdeep_candidates:
        missing_components.append("pDeep3")
    complete = not missing_components
    formula_terms = ["PhosphoRS_score"]
    if args.autort_candidates:
        formula_terms.append("rtRatio / max_rtRatio")
    if args.pdeep_candidates:
        formula_terms.append("entropy / max_entropy")
    formula_terms.append("detectability / max_detectability")
    formula = "10^(" + " * ".join(formula_terms) + " / 10), normalized within spectrum"
    metrics = {
        "method": "PhosSight-DDA-pretrained-fusion" if complete else "PhosSight-pretrained-partial-fusion",
        "split": args.split,
        "input_psms": int(len(psm)),
        "scored_psms": int(len(summary)),
        "candidate_count": int(len(scored)),
        "coverage": float(len(summary) / len(psm)) if len(psm) else 0.0,
        "top1_accuracy": (
            float(summary["truth_match"].dropna().astype(bool).mean())
            if len(summary) and summary["truth_match"].notna().any()
            else None
        ),
        "mean_score_margin": float(summary["score_margin"].mean()) if len(summary) else 0.0,
        "formula": formula,
        "official_pretrained_phosdetect": args.phosdetect_provenance == "official_pretrained_frozen",
        "official_pretrained_autort": bool(args.autort_candidates)
        and args.autort_provenance == "official_pretrained_frozen",
        "official_pretrained_pdeep3": bool(args.pdeep_candidates)
        and args.pdeep_provenance == "official_pretrained_frozen",
        "initialized_from_official_pretrained": {
            "PhosDetect": args.phosdetect_provenance.startswith("official_pretrained"),
            "AutoRT": bool(args.autort_candidates) and "official_pretrained" in args.autort_provenance,
            "pDeep3": bool(args.pdeep_candidates) and "official_pretrained" in args.pdeep_provenance,
        },
        "component_provenance": {
            "PhosphoRS": "official_algorithm_frozen",
            "PhosDetect": args.phosdetect_provenance,
            "AutoRT": args.autort_provenance if args.autort_candidates else "not_used",
            "pDeep3": args.pdeep_provenance if args.pdeep_candidates else "not_used",
        },
        "complete_phossight_fusion": complete,
        "missing_components": missing_components,
        "truth_source": (
            "benchmark ground truth used only for final evaluation"
            if len(summary) and summary["truth_match"].notna().any()
            else "not_loaded_during_inference"
        ),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="ascii")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
