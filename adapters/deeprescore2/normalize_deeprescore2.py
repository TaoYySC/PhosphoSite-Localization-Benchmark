#!/usr/bin/env python3
"""Build truth-blind frozen DeepRescore2 localization scores from cached predictors."""

from __future__ import annotations

import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = DATA


def canonicalize_spectrum_id(value: object) -> str:
    """Align deposited mzXML/mzML/MGF spectrum ids to freeze `.raw:scan=` form."""
    text = str(value)
    for old in (".mzXML:", ".mzML:", ".mgf:", ".MGF:"):
        text = text.replace(old, ".raw:")
    return text


def source_paths(dataset: str) -> tuple[Path, Path, Path, Path]:
    base = ROOT / "results" / dataset / "strict_frozen_zero_shot_fullcohort_v1"
    components = base / "raw" / "phossight_components"
    benchmark = base / "inference" / "benchmark_psm.tsv"
    if dataset == "PXD000138":
        benchmark = ROOT / "results/PXD000138/dl_benchmark_v1/benchmark_psm.tsv"
        phosphors = ROOT / "results/PXD000138/benchmark_v1/tools/phosphors/benchmark/candidate_scores.tsv"
    elif dataset == "PXD031171":
        phosphors = base / "raw/phosphors/candidate_scores.tsv"
    elif dataset in {
        "PXD028601", "PXD006722", "PXD007058",
        "PXD004573", "PXD008707", "PXD013210", "PXD014525", "PXD000759",
    }:
        benchmark = ROOT / f"results/{dataset}/dl_benchmark_v1/benchmark_psm.tsv"
        phosphors = (
            ROOT
            / f"results/{dataset}/benchmark_inputs/msfragger_primary/native/phosphors/candidate_scores.tsv"
        )
        components = (
            ROOT / f"results/{dataset}/benchmark_inputs/msfragger_primary/native/phossight_components"
        )
    else:
        raise ValueError("PXD023665 requires explicit component paths")
    return (
        benchmark,
        phosphors,
        components / "autort_candidate_scores.tsv",
        components / "pdeep3_candidate_scores.tsv",
    )


def normalized_ratio(frame: pd.DataFrame, value: str) -> pd.Series:
    maximum = frame.groupby("spectrum_id")[value].transform("max").astype(float)
    return np.divide(
        frame[value].astype(float),
        maximum,
        out=np.zeros(len(frame), dtype=float),
        where=maximum.to_numpy() > 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[
            "PXD000138", "PXD031171", "PXD023665", "PXD028601", "PXD006722", "PXD007058",
            "PXD004573", "PXD008707", "PXD013210", "PXD014525", "PXD000759",
        ],
        required=True,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results/three_methods_reproduction",
    )
    parser.add_argument("--benchmark-psm", type=Path)
    parser.add_argument("--phosphors-candidates", type=Path)
    parser.add_argument("--autort-candidates", type=Path)
    parser.add_argument("--pdeep-candidates", type=Path)
    parser.add_argument(
        "--variant", choices=["full", "supplement", "fullcohort"], default="full"
    )
    parser.add_argument(
        "--pxd000138-scope", choices=["holdout", "remaining", "all"], default="holdout"
    )
    args = parser.parse_args()

    explicit = (
        args.benchmark_psm,
        args.phosphors_candidates,
        args.autort_candidates,
        args.pdeep_candidates,
    )
    if any(explicit) and not all(explicit):
        raise ValueError("All four explicit component paths must be supplied together")
    if all(explicit):
        benchmark_path, phosphors_path, autort_path, pdeep_path = explicit
    else:
        benchmark_path, phosphors_path, autort_path, pdeep_path = source_paths(args.dataset)
    benchmark = pd.read_csv(benchmark_path, sep="\t")
    if args.dataset == "PXD000138":
        if args.pxd000138_scope == "holdout":
            benchmark = benchmark.loc[benchmark["split"].eq("holdout")].copy()
        elif args.pxd000138_scope == "remaining":
            benchmark = benchmark.loc[~benchmark["split"].eq("holdout")].copy()
        elif args.pxd000138_scope != "all":
            raise ValueError(f"Unsupported PXD000138 scope: {args.pxd000138_scope}")
    elif args.pxd000138_scope != "holdout":
        parser.error("--pxd000138-scope is only valid for PXD000138")
    if benchmark["psm_id"].duplicated().any() or benchmark["spectrum_id"].duplicated().any():
        raise ValueError("Locked benchmark identifiers are not unique")

    phosphors = pd.read_csv(phosphors_path, sep="\t", dtype={"candidate_sites": str})
    autort = pd.read_csv(autort_path, sep="\t", dtype={"candidate_sites": str})
    pdeep = pd.read_csv(pdeep_path, sep="\t", dtype={"candidate_sites": str})
    benchmark["spectrum_id"] = benchmark["spectrum_id"].map(canonicalize_spectrum_id)
    phosphors["spectrum_id"] = phosphors["spectrum_id"].map(canonicalize_spectrum_id)
    autort["spectrum_id"] = autort["spectrum_id"].map(canonicalize_spectrum_id)
    pdeep["spectrum_id"] = pdeep["spectrum_id"].map(canonicalize_spectrum_id)
    selected = set(benchmark["spectrum_id"])
    phosphors = phosphors.loc[phosphors["spectrum_id"].isin(selected), [
        "spectrum_id", "candidate_sites", "raw_score", "isoform_probability"
    ]]
    autort = autort.loc[autort["spectrum_id"].isin(selected), [
        "candidate_id", "spectrum_id", "candidate_sites", "observed_rt_min",
        "predicted_rt_min", "rt_ratio"
    ]]
    pdeep = pdeep.loc[pdeep["spectrum_id"].isin(selected), [
        "candidate_id", "spectrum_id", "candidate_sites", "entropy"
    ]]

    candidates = phosphors.merge(
        autort, on=["spectrum_id", "candidate_sites"], how="inner", validate="one_to_one"
    ).merge(
        pdeep,
        on=["candidate_id", "spectrum_id", "candidate_sites"],
        how="inner",
        validate="one_to_one",
    )
    expected = int(benchmark["candidate_count"].sum())
    if len(candidates) != expected:
        raise ValueError(f"Candidate join lost rows: expected {expected}, observed {len(candidates)}")

    candidates["rt_ratio_normalized"] = normalized_ratio(candidates, "rt_ratio")
    candidates["entropy"] = pd.to_numeric(candidates["entropy"], errors="coerce").fillna(0).clip(lower=0)
    candidates["entropy_normalized"] = normalized_ratio(candidates, "entropy")
    candidates["combined_score"] = (
        candidates["raw_score"].astype(float)
        * candidates["rt_ratio_normalized"]
        * candidates["entropy_normalized"]
    )
    group_max = candidates.groupby("spectrum_id")["combined_score"].transform("max")
    candidates["probability_unnormalized"] = np.power(
        10.0, (candidates["combined_score"] - group_max) / 10.0
    )
    group_sum = candidates.groupby("spectrum_id")["probability_unnormalized"].transform("sum")
    candidates["autort_pDeep_Prob"] = candidates["probability_unnormalized"] / group_sum

    rows: list[dict[str, object]] = []
    for spectrum_id, group in candidates.groupby("spectrum_id", sort=False):
        ordered = group.sort_values(
            ["autort_pDeep_Prob", "candidate_sites"], ascending=[False, True]
        )
        top_probability = float(ordered.iloc[0]["autort_pDeep_Prob"])
        winners = ordered.loc[np.isclose(
            ordered["autort_pDeep_Prob"].astype(float), top_probability, atol=1e-12
        )]
        runner_probability = (
            float(ordered.iloc[len(winners)]["autort_pDeep_Prob"])
            if len(winners) < len(ordered) else np.nan
        )
        rows.append({
            "spectrum_id": spectrum_id,
            "predicted_sites": ";".join(winners["candidate_sites"].astype(str)),
            "raw_score": top_probability - runner_probability if np.isfinite(runner_probability) else top_probability,
            "localization_probability": top_probability,
            "tie_count": len(winners),
            "candidate_count_scored": len(ordered),
        })
    top = pd.DataFrame(rows)
    result = benchmark[["psm_id", "spectrum_id"]].merge(
        top, on="spectrum_id", how="left", validate="one_to_one"
    )
    result["supported"] = result["candidate_count_scored"].notna()
    result["successfully_predicted"] = result["supported"] & result["tie_count"].eq(1)
    result["failure_reason"] = ""
    result.loc[~result["supported"], "failure_reason"] = "missing_frozen_component"
    result.loc[result["supported"] & ~result["successfully_predicted"], "failure_reason"] = "tied_top_probability"
    result["dataset"] = args.dataset
    result["method"] = "DeepRescore2_frozen_pretrained"
    result["estimated_flr"] = pd.NA
    result["method_variant"] = "official_deep_relocalization_formula_frozen_pretrained"

    output = args.output_root / "DeepRescore2_frozen_pretrained" / args.dataset / args.variant
    output.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output / "candidate_scores.tsv", sep="\t", index=False)
    columns = [
        "psm_id", "dataset", "method", "predicted_sites", "raw_score",
        "localization_probability", "estimated_flr", "supported",
        "successfully_predicted", "failure_reason", "method_variant", "spectrum_id",
        "tie_count", "candidate_count_scored",
    ]
    result.to_csv(output / "standardized_predictions.tsv", sep="\t", index=False, columns=columns)
    provenance = {
        "dataset": args.dataset,
        "method_variant": "DeepRescore2_frozen_pretrained",
        "formula": "10^(PhosphoRS_score * normalized_rt_ratio * normalized_entropy / 10), normalized within spectrum",
        "training_during_workflow": False,
        "final_finetuned_checkpoint_available": False,
        "benchmark_psm": str(benchmark_path),
        "phosphors_candidates": str(phosphors_path),
        "autort_candidates": str(autort_path),
        "pdeep3_candidates": str(pdeep_path),
        "locked_psms": len(result),
        "candidate_rows": len(candidates),
        "successful_predictions": int(result["successfully_predicted"].sum()),
        "pxd000138_scope": args.pxd000138_scope if args.dataset == "PXD000138" else "not_applicable",
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (("benchmark_psm", benchmark_path), ("phosphors_candidates", phosphors_path),
                               ("autort_candidates", autort_path), ("pdeep3_candidates", pdeep_path))
        },
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
