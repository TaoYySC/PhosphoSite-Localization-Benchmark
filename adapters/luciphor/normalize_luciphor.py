#!/usr/bin/env python3
"""Normalize LuciPHOr2 results without accessing localization truth."""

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
from pathlib import Path

import pandas as pd


ROOT = DATA


def predicted_sites(modified_sequence: str) -> str:
    sites = [
        index + 1
        for index, residue in enumerate(str(modified_sequence))
        if residue in {"s", "t", "y"}
    ]
    return ";".join(str(site) for site in sites)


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
        "--variant", choices=["pilot", "full", "supplement", "fullcohort"], default="full"
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "results/three_methods_reproduction"
    )
    args = parser.parse_args()

    work = args.output_root / f"LuciPHOr2/{args.dataset}/{args.variant}"
    mapping = pd.read_csv(work / "psm_map.tsv", sep="\t")
    raw = pd.read_csv(work / "luciphor_results.tsv", sep="\t")
    if mapping["psm_id"].duplicated().any() or mapping["specId"].duplicated().any():
        raise ValueError("Duplicate PSM mapping")
    if raw["specId"].duplicated().any():
        raise ValueError("Duplicate LuciPHOr2 specId")

    merged = mapping.merge(raw, on="specId", how="left", validate="one_to_one")
    merged["successfully_predicted"] = merged["predictedPep1"].notna()
    merged["supported"] = True
    merged["failure_reason"] = merged["successfully_predicted"].map(
        {True: "", False: "luciphor_no_output"}
    )
    merged["predicted_sites"] = merged["predictedPep1"].fillna("").map(predicted_sites)
    merged["dataset"] = args.dataset
    merged["method"] = "LuciPHOr2"
    merged["method_variant"] = "official_jar_hcd_search_psm_model"
    merged["raw_score"] = merged["deltaScore"]
    merged["localization_probability"] = pd.NA
    merged["estimated_flr"] = merged["localFLR"]

    columns = [
        "psm_id", "dataset", "method", "predicted_sites", "raw_score",
        "localization_probability", "estimated_flr", "supported",
        "successfully_predicted", "failure_reason", "method_variant", "specId",
        "peptide", "predictedPep1", "predictedPep2", "numPPS", "numRPS",
        "pepProphet", "deltaScore", "pep1score", "pep2score", "globalFLR", "localFLR",
    ]
    output = work / "standardized_predictions.tsv"
    merged.to_csv(output, sep="\t", index=False, columns=columns)
    print(f"input_psms={len(mapping)}")
    print(f"raw_outputs={len(raw)}")
    print(f"successful={int(merged['successfully_predicted'].sum())}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
