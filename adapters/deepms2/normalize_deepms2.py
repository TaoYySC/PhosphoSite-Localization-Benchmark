#!/usr/bin/env python3
"""Normalize DeepMS2-phospho output with a locked-list left join."""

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
import re
from pathlib import Path

import pandas as pd


ROOT = DATA


def numeric_sites(value: object) -> str:
    if pd.isna(value) or str(value) == "ambiguous":
        return ""
    return ";".join(re.findall(r"[STY](\d+)", str(value)))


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
    parser.add_argument("--common-root", type=Path, default=ROOT / "benchmark_input")
    args = parser.parse_args()

    work = args.output_root / f"DeepMS2-phospho/{args.dataset}/{args.variant}"
    common = pd.read_csv(args.common_root / args.dataset / "common_psms.tsv", sep="\t")
    support = pd.read_csv(work / "support_status.tsv", sep="\t")
    mapping = pd.read_csv(work / "psm_map.tsv", sep="\t", dtype={"spectrum": str})
    raw = pd.read_csv(work / "spectral_matching_result.csv", dtype={"file": str})
    raw["spectrum"] = raw.apply(
        lambda row: f"{row['file']}.{int(row['scan'])}.{int(row['scan'])}", axis=1
    )
    if raw["spectrum"].duplicated().any() or mapping["spectrum"].duplicated().any():
        raise ValueError("Duplicate spectrum identifier")
    result = mapping[["psm_id", "spectrum"]].merge(
        raw, on="spectrum", how="left", validate="one_to_one"
    )
    result = common[["psm_id"]].merge(support, on="psm_id", validate="one_to_one").merge(
        result, on="psm_id", how="left", validate="one_to_one"
    )
    tied = result["site"].eq("ambiguous")
    has_output = result["site"].notna()
    result["successfully_predicted"] = result["supported"] & has_output & ~tied
    result.loc[result["supported"] & ~has_output, "failure_reason"] = "deepms2_no_output"
    result.loc[result["supported"] & tied, "failure_reason"] = "tied_top_score"
    result["predicted_sites"] = result["site"].map(numeric_sites)
    result["dataset"] = args.dataset
    result["method"] = "DeepMS2-phospho"
    result["method_variant"] = "official_deepdia_neutral_loss_budding"
    result["raw_score"] = result["delta_score"]
    result["localization_probability"] = pd.NA
    result["estimated_flr"] = pd.NA

    columns = [
        "psm_id", "dataset", "method", "predicted_sites", "raw_score",
        "localization_probability", "estimated_flr", "supported",
        "successfully_predicted", "failure_reason", "method_variant", "spectrum",
        "charge", "original", "peptide", "score", "delta_score", "site",
    ]
    output = work / "standardized_predictions.tsv"
    result.to_csv(output, sep="\t", index=False, columns=columns)
    print(f"locked_psms={len(result)}")
    print(f"supported={int(result['supported'].sum())}")
    print(f"raw_top_outputs={len(raw)}")
    print(f"successful={int(result['successfully_predicted'].sum())}")
    print(f"ties={int(tied.sum())}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
