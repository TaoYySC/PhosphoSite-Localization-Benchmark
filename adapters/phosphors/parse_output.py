#!/usr/bin/env python3
"""Validate phosphoRS output and convert it to benchmark long tables."""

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
import itertools
import math
from collections import defaultdict
from pathlib import Path

from adapters.phosphors.common import (
    parse_isoform_sites,
    parse_positions,
    read_tsv,
    write_tsv,
)


CANDIDATE_FIELDS = [
    "spectrum_id",
    "tool",
    "tool_version",
    "parameter_set_id",
    "candidate_sites",
    "candidate_rank",
    "raw_score",
    "site_probabilities",
    "isoform_probability",
    "delta_score",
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
    "observed_candidate_count",
    "top_isoform_sets",
    "top_probability",
    "runner_up_probability",
    "probability_margin",
    "top_score",
    "runner_up_score",
    "score_margin",
    "tie_count",
    "status",
    "reason_code",
]

COVERAGE_FIELDS = [
    "spectrum_id",
    "expected_candidate_count",
    "observed_candidate_count",
    "status",
    "reason_code",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate_group(mapping: dict[str, str], rows: list[dict[str, str]]) -> str:
    expected_sites = parse_positions(mapping["candidate_sites"])
    n_phospho = int(mapping["n_phospho"])
    expected = set(itertools.combinations(expected_sites, n_phospho))
    observed = [parse_isoform_sites(row["Isoform.Sites"]) for row in rows]
    if len(observed) != len(set(observed)):
        return "DUPLICATE_ISOFORM"
    if set(observed) != expected:
        return "INCOMPLETE_CANDIDATE_SPACE"
    if len(rows) != int(mapping["candidate_combination_count"]):
        return "CANDIDATE_COUNT_MISMATCH"
    return ""


def parse(args: argparse.Namespace) -> None:
    mapping_rows = read_tsv(args.input_dir / "input_mapping.tsv")
    input_coverage = {
        row["spectrum_id"]: row
        for row in read_tsv(args.input_dir / "input_coverage.tsv")
    }
    mapping = {row["spectrum_name"]: row for row in mapping_rows}
    output_rows = read_csv(args.output_csv)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    unknown_names = set()
    for row in output_rows:
        name = row["Spectrum.Name"]
        if name not in mapping:
            unknown_names.add(name)
        else:
            grouped[name].append(row)
    if unknown_names:
        raise ValueError(f"phosphoRS output contains unknown spectra: {sorted(unknown_names)}")

    candidate_rows: list[dict] = []
    summary_rows: list[dict] = []
    coverage_rows: list[dict] = []

    for spectrum_id, input_row in input_coverage.items():
        mapped = mapping.get(spectrum_id)
        rows = grouped.get(spectrum_id, [])
        expected_count = int(input_row["candidate_combination_count"] or 0)
        if input_row["status"] != "ready":
            summary_rows.append(
                {
                    "spectrum_id": spectrum_id,
                    "tool": "phosphoRS",
                    "tool_version": args.tool_version,
                    "parameter_set_id": args.parameter_set_id,
                    "peptide_sequence": input_row["peptide_sequence"],
                    "n_phospho": input_row["n_phospho"],
                    "candidate_combination_count": expected_count,
                    "observed_candidate_count": 0,
                    "status": input_row["status"],
                    "reason_code": input_row["reason_code"],
                }
            )
            coverage_rows.append(
                {
                    "spectrum_id": spectrum_id,
                    "expected_candidate_count": expected_count,
                    "observed_candidate_count": 0,
                    "status": input_row["status"],
                    "reason_code": input_row["reason_code"],
                }
            )
            continue

        if mapped is None or not rows:
            reason = "MISSING_TOOL_OUTPUT"
            summary_rows.append(
                {
                    "spectrum_id": spectrum_id,
                    "tool": "phosphoRS",
                    "tool_version": args.tool_version,
                    "parameter_set_id": args.parameter_set_id,
                    "peptide_sequence": input_row["peptide_sequence"],
                    "n_phospho": input_row["n_phospho"],
                    "candidate_combination_count": expected_count,
                    "observed_candidate_count": 0,
                    "status": "tool_error",
                    "reason_code": reason,
                }
            )
            coverage_rows.append(
                {
                    "spectrum_id": spectrum_id,
                    "expected_candidate_count": expected_count,
                    "observed_candidate_count": 0,
                    "status": "tool_error",
                    "reason_code": reason,
                }
            )
            continue

        validation_error = validate_group(mapped, rows)
        ranked = sorted(
            rows,
            key=lambda row: (
                -float(row["Isoform.Probability"]),
                -float(row["Isoform.Score"]),
                parse_isoform_sites(row["Isoform.Sites"]),
            ),
        )
        top_probability = float(ranked[0]["Isoform.Probability"])
        tied = [
            row
            for row in ranked
            if math.isclose(
                float(row["Isoform.Probability"]),
                top_probability,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ]
        status = "tool_error" if validation_error else ("ambiguous" if len(tied) > 1 else "success")
        reason = validation_error or ("TIED_TOP_PROBABILITY" if len(tied) > 1 else "")
        runner_index = len(tied) if len(tied) < len(ranked) else 0
        runner_probability = float(ranked[runner_index]["Isoform.Probability"])
        runner_score = float(ranked[runner_index]["Isoform.Score"])
        top_score = float(ranked[0]["Isoform.Score"])

        for rank, row in enumerate(ranked, 1):
            candidate_rows.append(
                {
                    "spectrum_id": spectrum_id,
                    "tool": "phosphoRS",
                    "tool_version": args.tool_version,
                    "parameter_set_id": args.parameter_set_id,
                    "candidate_sites": ";".join(map(str, parse_isoform_sites(row["Isoform.Sites"]))),
                    "candidate_rank": rank,
                    "raw_score": row["Isoform.Score"],
                    "site_probabilities": row["Peptide.SitePrediction"],
                    "isoform_probability": row["Isoform.Probability"],
                    "delta_score": top_score - float(row["Isoform.Score"]),
                    "status": status,
                    "reason_code": reason,
                }
            )

        summary_rows.append(
            {
                "spectrum_id": spectrum_id,
                "tool": "phosphoRS",
                "tool_version": args.tool_version,
                "parameter_set_id": args.parameter_set_id,
                "peptide_sequence": mapped["peptide_sequence"],
                "n_phospho": mapped["n_phospho"],
                "candidate_combination_count": expected_count,
                "observed_candidate_count": len(rows),
                "top_isoform_sets": "|".join(
                    ";".join(map(str, parse_isoform_sites(row["Isoform.Sites"])))
                    for row in tied
                ),
                "top_probability": top_probability,
                "runner_up_probability": runner_probability,
                "probability_margin": top_probability - runner_probability,
                "top_score": top_score,
                "runner_up_score": runner_score,
                "score_margin": top_score - runner_score,
                "tie_count": len(tied),
                "status": status,
                "reason_code": reason,
            }
        )
        coverage_rows.append(
            {
                "spectrum_id": spectrum_id,
                "expected_candidate_count": expected_count,
                "observed_candidate_count": len(rows),
                "status": status,
                "reason_code": reason,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output_dir / "candidate_scores.tsv", candidate_rows, CANDIDATE_FIELDS)
    write_tsv(args.output_dir / "localization_summary.tsv", summary_rows, SUMMARY_FIELDS)
    write_tsv(args.output_dir / "coverage.tsv", coverage_rows, COVERAGE_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tool-version", default="3.1")
    parser.add_argument("--parameter-set-id", required=True)
    parse(parser.parse_args())


if __name__ == "__main__":
    main()
