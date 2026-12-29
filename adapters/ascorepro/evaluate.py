#!/usr/bin/env python3
"""Join AScorePro top predictions with held-out truth for evaluation only."""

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

from adapters.ascorepro.common import read_tsv, write_tsv


FIELDS = [
    "spectrum_id",
    "true_sites",
    "top_isoform_sets",
    "status",
    "exact_match",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    summary = read_tsv(args.summary)
    truth = {row["spectrum_id"]: row["true_sites"] for row in read_tsv(args.truth)}
    rows = []
    for prediction in summary:
        spectrum_id = prediction["spectrum_id"]
        if spectrum_id not in truth:
            continue
        top_isoforms = {
            value for value in prediction["top_isoform_sets"].split("|") if value
        }
        exact = truth[spectrum_id] in top_isoforms
        rows.append(
            {
                "spectrum_id": spectrum_id,
                "true_sites": truth[spectrum_id],
                "top_isoform_sets": prediction["top_isoform_sets"],
                "status": prediction["status"],
                "exact_match": str(exact).lower(),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output_dir / "evaluation.tsv", rows, FIELDS)
    successful = [row for row in rows if row["status"] == "success"]
    metrics = {
        "truth_psm_count": len(rows),
        "successful_count": len(successful),
        "internally_scored_candidate_count": sum(
            int(row["scored_candidate_count"] or 0) for row in summary
        ),
        "exported_candidate_count": sum(
            int(row["exported_candidate_count"] or 0) for row in summary
        ),
        "exported_top_exact_match_count": sum(
            row["exact_match"] == "true" for row in successful
        ),
        "top_tie_psm_count": sum(
            int(row.get("top_tie_count", "0") or 0) > 1 for row in summary
        ),
    }
    metrics["exported_top_exact_accuracy"] = (
        metrics["exported_top_exact_match_count"] / len(successful)
        if successful
        else None
    )
    metrics["tie_aware_top_exact_accuracy"] = metrics["exported_top_exact_accuracy"]
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
