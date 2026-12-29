#!/usr/bin/env python3
"""Validate AScorePro's top-only batch output for benchmark use."""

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
import csv
from pathlib import Path

from adapters.ascorepro.common import (
    phospho_sites_from_annotated,
    read_tsv,
    write_tsv,
)


TOP_FIELDS = [
    "spectrum_id",
    "tool",
    "tool_version",
    "parameter_set_id",
    "candidate_sites",
    "candidate_rank",
    "raw_score",
    "site_scores",
    "status",
    "reason_code",
]

SUMMARY_FIELDS = [
    "spectrum_id",
    "tool",
    "tool_version",
    "parameter_set_id",
    "peptide_sequence",
    "n_phospho",
    "candidate_combination_count",
    "scored_candidate_count",
    "exported_candidate_count",
    "top_isoform_sets",
    "top_score",
    "status",
    "reason_code",
]

COVERAGE_FIELDS = [
    "spectrum_id",
    "expected_candidate_count",
    "scored_candidate_count",
    "exported_candidate_count",
    "status",
    "reason_code",
]


def read_tool_output(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse(args: argparse.Namespace) -> None:
    mapping_rows = read_tsv(args.input_dir / "input_mapping.tsv")
    input_coverage = {
        row["spectrum_id"]: row
        for row in read_tsv(args.input_dir / "input_coverage.tsv")
    }
    mapping = {row["spectrum_id"]: row for row in mapping_rows}
    output_rows = read_tool_output(args.output_tsv)
    output = {row["ID"]: row for row in output_rows}
    if len(output) != len(output_rows):
        raise ValueError("AScorePro output contains duplicate IDs")
    unknown = sorted(set(output) - set(mapping))
    if unknown:
        raise ValueError(f"AScorePro output contains unknown IDs: {unknown}")

    top_rows: list[dict] = []
    summary_rows: list[dict] = []
    coverage_rows: list[dict] = []
    for spectrum_id, input_row in input_coverage.items():
        expected = int(input_row["candidate_combination_count"] or 0)
        mapped = mapping.get(spectrum_id)
        tool_row = output.get(spectrum_id)
        if input_row["status"] != "ready":
            status = input_row["status"]
            reason = input_row["reason_code"]
            scored = exported = 0
            top_sites = ""
            top_score = ""
        elif mapped is None or tool_row is None:
            status = "tool_error"
            reason = "MISSING_TOOL_OUTPUT"
            scored = exported = 0
            top_sites = ""
            top_score = ""
        else:
            scored = int(tool_row["PeptidesScored"])
            exported = 1
            top_sites = ";".join(map(str, phospho_sites_from_annotated(tool_row["Peptide"])))
            top_score = tool_row["Score"]
            if scored != expected:
                status = "tool_error"
                reason = "CANDIDATE_COUNT_MISMATCH"
            else:
                status = "success"
                reason = "TOP_ONLY_EXPORT"
            site_scores = []
            for key, value in tool_row.items():
                if key.startswith("SiteScore") and value and value != "\\N":
                    site_scores.append(value)
            top_rows.append(
                {
                    "spectrum_id": spectrum_id,
                    "tool": "AScorePro-MOB",
                    "tool_version": args.tool_version,
                    "parameter_set_id": args.parameter_set_id,
                    "candidate_sites": top_sites,
                    "candidate_rank": 1,
                    "raw_score": top_score,
                    "site_scores": ";".join(site_scores),
                    "status": status,
                    "reason_code": reason,
                }
            )

        summary_rows.append(
            {
                "spectrum_id": spectrum_id,
                "tool": "AScorePro-MOB",
                "tool_version": args.tool_version,
                "parameter_set_id": args.parameter_set_id,
                "peptide_sequence": mapped["peptide_sequence"] if mapped else "",
                "n_phospho": mapped["n_phospho"] if mapped else "",
                "candidate_combination_count": expected,
                "scored_candidate_count": scored,
                "exported_candidate_count": exported,
                "top_isoform_sets": top_sites,
                "top_score": top_score,
                "status": status,
                "reason_code": reason,
            }
        )
        coverage_rows.append(
            {
                "spectrum_id": spectrum_id,
                "expected_candidate_count": expected,
                "scored_candidate_count": scored,
                "exported_candidate_count": exported,
                "status": status,
                "reason_code": reason,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output_dir / "top_predictions.tsv", top_rows, TOP_FIELDS)
    write_tsv(args.output_dir / "localization_summary.tsv", summary_rows, SUMMARY_FIELDS)
    write_tsv(args.output_dir / "coverage.tsv", coverage_rows, COVERAGE_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-tsv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tool-version", default="v0.1.11")
    parser.add_argument("--parameter-set-id", required=True)
    parse(parser.parse_args())


if __name__ == "__main__":
    main()
