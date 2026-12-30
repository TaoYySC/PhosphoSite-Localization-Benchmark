#!/usr/bin/env python3
"""Paired peptide-family statistics for integration, external evaluation and ablation."""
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

import pandas as pd

from pipelines.statistics.common import (
    OUT, ROOT, apply_bh, equal_dataset_bootstrap, stats_row, write_tsv,
)

FIGURE4 = ROOT / "results/unified_strict_accuracy/figure4/results/paired_calls.parquet"
FIGURE5 = ROOT / "Figure5_Prosit_Workspace/evaluation/paired_psm_outcomes.parquet"
ABLATION = ROOT / "results/unified_strict_accuracy/figure4/ablation/ablation_psm_predictions.parquet"
STRATEGIES = ("T", "P", "TP")
DISPLAY = {"Andromeda": "MaxQuant", "DeepMS2": "DeepMS2-phospho"}


def display_method(method: str) -> str:
    return DISPLAY.get(method, method)


def figure4_stats() -> pd.DataFrame:
    calls = pd.read_parquet(FIGURE4)
    rows = []
    for (dataset, group, method), part in calls.groupby(["dataset", "group", "method"], sort=True):
        families = part.leakage_cluster
        for strategy in STRATEGIES:
            key = strategy.lower()
            unique_col = f"{key}_unique"
            rows.append(dict(
                analysis="Figure 4 enhancement",
                dataset=dataset,
                group=group,
                method=method,
                display_method=display_method(method),
                strategy=strategy,
                comparison="Combined versus Original",
                family_definition="leakage_cluster",
                **stats_row(
                    part.original_correct,
                    part[f"{key}_correct"],
                    families,
                    part.original_unique if "original_unique" in part.columns else None,
                    part[unique_col] if unique_col in part.columns else None,
                ),
            ))
    return apply_bh(pd.DataFrame(rows), "Figure 4 enhancement comparisons")


def figure5_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    outcomes = pd.read_parquet(FIGURE5)
    rows = []
    macro_rows = []
    for dataset, part in outcomes.groupby("dataset", sort=True):
        for method, method_part in part.groupby("method"):
            for strategy in STRATEGIES:
                block = method_part[method_part.strategy.eq(strategy)]
                if block.empty:
                    continue
                rows.append(dict(
                    analysis="Figure 5 enhancement",
                    dataset=dataset,
                    group="All evaluated PSMs",
                    method=method,
                    display_method=display_method(method),
                    strategy=strategy,
                    comparison="Combined versus Original",
                    family_definition="Figure 5 peptide family",
                    **stats_row(
                        block.Original_correct,
                        block.Enhanced_correct,
                        block.family,
                        block.Original_unique,
                        block.Enhanced_unique,
                    ),
                ))
        if "group" in part.columns:
            for group, group_part in part.groupby("group", sort=True):
                if group not in {"G2", "G3"}:
                    continue
                for method, method_part in group_part.groupby("method"):
                    for strategy in STRATEGIES:
                        block = method_part[method_part.strategy.eq(strategy)]
                        if block.empty:
                            continue
                        rows.append(dict(
                            analysis="Figure 5 enhancement",
                            dataset=dataset,
                            group=group,
                            method=method,
                            display_method=display_method(method),
                            strategy=strategy,
                            comparison="Combined versus Original",
                            family_definition="Figure 5 peptide family",
                            **stats_row(
                                block.Original_correct,
                                block.Enhanced_correct,
                                block.family,
                                block.Original_unique,
                                block.Enhanced_unique,
                            ),
                        ))
    for method, method_part in outcomes.groupby("method"):
        for strategy in STRATEGIES:
            block = method_part[method_part.strategy.eq(strategy)].copy()
            if block.empty:
                continue
            by_dataset = block.groupby("dataset")[["Original_correct", "Enhanced_correct"]].mean()
            delta = 100.0 * (by_dataset.Enhanced_correct - by_dataset.Original_correct)
            lo, hi = equal_dataset_bootstrap(block.rename(columns={
                "Original_correct": "original",
                "Enhanced_correct": "enhanced",
            }))
            macro_rows.append(dict(
                analysis="Figure 5 equal-dataset mean",
                method=method,
                display_method=display_method(method),
                strategy=strategy,
                datasets=int(block.dataset.nunique()),
                original_accuracy=float(by_dataset.Original_correct.mean()),
                enhanced_accuracy=float(by_dataset.Enhanced_correct.mean()),
                delta_pp=float(delta.mean()),
                ci_low_pp=lo,
                ci_high_pp=hi,
                bootstrap_replicates=5000,
            ))
    return apply_bh(pd.DataFrame(rows), "Figure 5 enhancement comparisons"), pd.DataFrame(macro_rows)


def ablation_stats() -> pd.DataFrame:
    pred = pd.read_parquet(ABLATION)
    comparisons = [
        ("Combined versus Original", "Original", "Combined"),
        ("Combined versus Native score only", "Native score only", "Combined"),
        ("Combined versus Expanded evidence only", "Expanded evidence only", "Combined"),
        ("Expanded evidence only versus Original", "Original", "Expanded evidence only"),
        ("Native score only versus Original", "Original", "Native score only"),
    ]
    rows = []
    for (dataset, group, method, strategy), part in pred.groupby(["dataset", "group", "method", "strategy"], sort=True):
        wide = part.pivot(index="psm_id", columns="condition", values=["correct", "unique", "family"])
        families = wide["family"]["Original"]
        for name, left, right in comparisons:
            rows.append(dict(
                analysis="Diagnostic evidence ablation",
                dataset=dataset,
                group=group,
                method=method,
                display_method=display_method(method),
                strategy=strategy,
                comparison=name,
                family_definition="leakage_cluster",
                **stats_row(
                    wide["correct"][left],
                    wide["correct"][right],
                    families,
                    wide["unique"][left],
                    wide["unique"][right],
                ),
            ))
    return apply_bh(pd.DataFrame(rows), "Ablation comparisons")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f4 = figure4_stats()
    f5, macro = figure5_stats()
    abl = ablation_stats()
    write_tsv(f4, OUT / "figure4_paired_statistics.tsv")
    write_tsv(f5, OUT / "figure5_paired_statistics.tsv")
    write_tsv(macro, OUT / "figure5_equal_dataset_means.tsv")
    write_tsv(abl, OUT / "ablation_paired_statistics.tsv")


if __name__ == "__main__":
    main()
