#!/usr/bin/env python3
"""Evaluate PTMProphet predictions against held-out benchmark truth."""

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
from pathlib import Path

from adapters.ptmprophet.common import read_tsv, write_tsv


FIELDS = [
    "spectrum_id",
    "true_sites",
    "top_isoform_sets",
    "status",
    "truth_in_top_ties",
    "unique_top_exact_match",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    summaries = read_tsv(args.summary)
    truth = {row["spectrum_id"]: row["true_sites"] for row in read_tsv(args.truth)}
    rows = []
    for prediction in summaries:
        spectrum_id = prediction["spectrum_id"]
        if spectrum_id not in truth:
            continue
        top_sets = {value for value in prediction["top_isoform_sets"].split("|") if value}
        match = truth[spectrum_id] in top_sets
        rows.append(
            {
                "spectrum_id": spectrum_id,
                "true_sites": truth[spectrum_id],
                "top_isoform_sets": prediction["top_isoform_sets"],
                "status": prediction["status"],
                "truth_in_top_ties": str(match).lower(),
                "unique_top_exact_match": str(
                    match and prediction["status"] == "success"
                ).lower(),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output_dir / "evaluation.tsv", rows, FIELDS)
    metrics = {
        "truth_psm_count": len(rows),
        "successful_count": sum(row["status"] == "success" for row in rows),
        "ambiguous_count": sum(row["status"] == "ambiguous" for row in rows),
        "truth_in_top_ties_count": sum(row["truth_in_top_ties"] == "true" for row in rows),
        "unique_top_exact_match_count": sum(
            row["unique_top_exact_match"] == "true" for row in rows
        ),
    }
    metrics["truth_in_top_ties_accuracy"] = (
        metrics["truth_in_top_ties_count"] / len(rows) if rows else None
    )
    metrics["unique_top_exact_accuracy"] = (
        metrics["unique_top_exact_match_count"] / len(rows) if rows else None
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
