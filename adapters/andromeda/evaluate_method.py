#!/usr/bin/env python3
"""Evaluate a standardized localization table; this is the only truth-reading step."""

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


def load_truth(dataset: str, pxd000138_scope: str = "holdout") -> pd.DataFrame:
    if dataset == "PXD000138":
        path = ROOT / "results/PXD000138/dl_benchmark_v1/benchmark_psm.tsv"
        truth = pd.read_csv(path, sep="\t", usecols=["psm_id", "truth_sites", "split"])
        if pxd000138_scope == "holdout":
            truth = truth.loc[truth["split"].eq("holdout")]
        elif pxd000138_scope == "remaining":
            truth = truth.loc[~truth["split"].eq("holdout")]
        elif pxd000138_scope != "all":
            raise ValueError(f"Unsupported PXD000138 scope: {pxd000138_scope}")
        truth = truth[["psm_id", "truth_sites"]]
    else:
        path = ROOT / "results/PXD031171/formal/benchmark/evaluation_truth.tsv"
        truth = pd.read_csv(path, sep="\t", usecols=["psm_id", "ground_truth_site"])
        truth = truth.rename(columns={"ground_truth_site": "truth_sites"})
    truth["truth_sites"] = truth["truth_sites"].astype(str)
    return truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["PXD000138", "PXD031171"], required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pxd000138-scope", choices=["holdout", "remaining", "all"], default="holdout"
    )
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions, sep="\t", dtype={"predicted_sites": str})
    if args.dataset != "PXD000138" and args.pxd000138_scope != "holdout":
        parser.error("--pxd000138-scope is only valid for PXD000138")
    truth = load_truth(args.dataset, args.pxd000138_scope)
    evaluated = predictions.merge(truth, on="psm_id", how="left", validate="one_to_one")
    if evaluated["truth_sites"].isna().any():
        raise ValueError("Missing evaluation truth after locked-list join")
    evaluated["correct"] = (
        evaluated["successfully_predicted"]
        & evaluated["predicted_sites"].fillna("").eq(evaluated["truth_sites"])
    )

    eligible = len(evaluated)
    successful = int(evaluated["successfully_predicted"].sum())
    correct = int(evaluated["correct"].sum())
    metrics = pd.DataFrame(
        [
            {
                "dataset": args.dataset,
                "method": predictions["method"].iloc[0],
                "eligible_psms": eligible,
                "successful_predictions": successful,
                "correct_predictions": correct,
                "coverage": successful / eligible,
                "top1_accuracy": correct / successful if successful else float("nan"),
                "overall_correct_rate": correct / eligible,
            }
        ]
    )

    ranked = evaluated.loc[evaluated["successfully_predicted"]].sort_values(
        ["raw_score", "psm_id"], ascending=[False, True]
    ).copy()
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked["cumulative_errors"] = (~ranked["correct"]).cumsum()
    ranked["true_flr"] = ranked["cumulative_errors"] / ranked["rank"]
    curve = ranked[
        ["psm_id", "rank", "raw_score", "estimated_flr", "correct", "true_flr"]
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(args.output_dir / "evaluated_predictions.tsv", sep="\t", index=False)
    metrics.to_csv(args.output_dir / "metrics.tsv", sep="\t", index=False)
    curve.to_csv(args.output_dir / "true_flr_curve.tsv", sep="\t", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
