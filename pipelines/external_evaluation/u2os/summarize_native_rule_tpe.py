#!/usr/bin/env python3
"""Summarize native-rule U2OS site counts into the Figure 5D plotting table.

Reads nine_tools_native_rule_tpe_counts.tsv and writes
nine_tools_native_rule_tpe_summary.tsv with Original, T, P and TP protein-site
counts and the corresponding deltas.
"""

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
from phosloc.paths import DATA

import pandas as pd

HERE = DATA / "figure5_real_dataset_flr/native_rule_coverage"
COUNTS = HERE / "nine_tools_native_rule_tpe_counts.tsv"
SUMMARY = HERE / "nine_tools_native_rule_tpe_summary.tsv"
STRATEGIES = ("T", "P", "TP")


def original_sites(part: pd.DataFrame) -> int:
    native = part[part.strategy.eq("Original") & part.call_source.eq("native call")]
    if native.empty:
        native = part[part.strategy.eq("Original")]
    if native.empty:
        raise ValueError("Original site count is missing")
    return int(native.unique_protein_sites.iloc[0])


def enhanced_sites(part: pd.DataFrame, strategy: str) -> int:
    selected = part[part.strategy.eq(strategy) & part.call_source.eq("enhanced top")]
    if selected.empty:
        selected = part[part.strategy.eq(strategy)]
    if selected.empty:
        raise ValueError(f"{strategy} site count is missing")
    return int(selected.unique_protein_sites.iloc[0])


def main() -> None:
    counts = pd.read_table(COUNTS)
    rows = []
    for (method, rule), part in counts.groupby(["method", "rule"], sort=False):
        original = original_sites(part)
        row = {"method": method, "rule": rule, "Original": original}
        for strategy in STRATEGIES:
            sites = enhanced_sites(part, strategy)
            row[strategy] = sites
            row[f"{strategy}_delta"] = sites - original
        rows.append(row)
    summary = pd.DataFrame(rows)
    HERE.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY, sep="\t", index=False)
    print("saved", SUMMARY)


if __name__ == "__main__":
    main()
