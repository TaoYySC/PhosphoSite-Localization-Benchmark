#!/usr/bin/env python3
"""Validate and normalize complete output from benchmark-patched AScorePro."""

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
import math
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from adapters.ascorepro.common import (
    parse_positions,
    phospho_sites_from_annotated,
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
    "ions_matched",
    "ions_total",
    "generator_index",
    "is_top_tie",
    "status",
    "reason_code",
]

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
    "top_tie_count",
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
    "top_tie_count",
    "status",
    "reason_code",
]

ERROR_FIELDS = ["spectrum_id", "native_scan", "error_type", "message"]


def read_tool_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def decimal_score(value: str) -> Decimal:
    try:
        score = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"invalid candidate score: {value!r}") from error
    if not score.is_finite():
        raise ValueError(f"non-finite candidate score: {value!r}")
    return score


def candidate_error(
    candidates: list[dict[str, str]],
    top_row: dict[str, str],
    mapping: dict[str, str],
    expected: int,
) -> str:
    if len(candidates) != expected:
        return "CANDIDATE_EXPORT_COUNT_MISMATCH"
    if int(top_row["PeptidesScored"]) != expected:
        return "TOP_SUMMARY_COUNT_MISMATCH"

    ranks = [int(row["CandidateRank"]) for row in candidates]
    if ranks != list(range(1, expected + 1)):
        return "INVALID_CANDIDATE_RANKS"

    expected_space = set(parse_positions(mapping["candidate_sites"]))
    n_phospho = int(mapping["n_phospho"])
    site_sets: list[tuple[int, ...]] = []
    scores: list[Decimal] = []
    for row in candidates:
        sites = parse_positions(row["PhosphoSites"])
        if tuple(sorted(sites)) != sites or len(sites) != n_phospho:
            return "INVALID_CANDIDATE_SITES"
        if not set(sites).issubset(expected_space):
            return "CANDIDATE_OUTSIDE_SEARCH_SPACE"
        if sites != phospho_sites_from_annotated(row["Peptide"]):
            return "CANDIDATE_ANNOTATION_MISMATCH"
        if int(row["PeptidesScored"]) != expected:
            return "CANDIDATE_COUNT_METADATA_MISMATCH"
        ions_matched = int(row["IonsMatched"])
        ions_total = int(row["IonsTotal"])
        if ions_matched < 0 or ions_total < 0 or ions_matched > ions_total:
            return "INVALID_ION_COUNTS"
        site_sets.append(sites)
        scores.append(decimal_score(row["Score"]))

    if len(site_sets) != len(set(site_sets)):
        return "DUPLICATE_CANDIDATE_SITES"
    if any(left < right for left, right in zip(scores, scores[1:])):
        return "CANDIDATES_NOT_SCORE_SORTED"
    if candidates[0]["Peptide"] != top_row["Peptide"]:
        return "TOP_PEPTIDE_MISMATCH"
    if not math.isclose(
        float(scores[0]), float(top_row["Score"]), rel_tol=0.0, abs_tol=5e-10
    ):
        return "TOP_SCORE_MISMATCH"
    return ""


def parse(args: argparse.Namespace) -> None:
    input_coverage_rows = read_tsv(args.input_dir / "input_coverage.tsv")
    mapping = {
        row["spectrum_id"]: row
        for row in read_tsv(args.input_dir / "input_mapping.tsv")
    }
    top_rows = read_tool_tsv(args.top_output)
    candidate_rows = read_tool_tsv(args.candidate_output)
    error_rows = read_tool_tsv(args.error_output)

    known_ids = {row["spectrum_id"] for row in input_coverage_rows}
    for rows, key, label in (
        (top_rows, "ID", "top"),
        (candidate_rows, "ID", "candidate"),
        (error_rows, "ID", "error"),
    ):
        unknown = sorted({row[key] for row in rows} - known_ids)
        if unknown:
            raise ValueError(f"AScorePro {label} output contains unknown IDs: {unknown}")

    top_by_id = {row["ID"]: row for row in top_rows}
    if len(top_by_id) != len(top_rows):
        raise ValueError("AScorePro top output contains duplicate IDs")
    errors_by_id = {row["ID"]: row for row in error_rows}
    if len(errors_by_id) != len(error_rows):
        raise ValueError("AScorePro error output contains duplicate IDs")
    candidates_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidate_rows:
        candidates_by_id[row["ID"]].append(row)

    normalized_candidates: list[dict] = []
    normalized_top: list[dict] = []
    summaries: list[dict] = []
    coverage: list[dict] = []
    normalized_errors = [
        {
            "spectrum_id": row["ID"],
            "native_scan": row["Scan"],
            "error_type": row["ErrorType"],
            "message": row["Message"],
        }
        for row in error_rows
    ]

    for input_row in input_coverage_rows:
        spectrum_id = input_row["spectrum_id"]
        expected = int(input_row["candidate_combination_count"] or 0)
        mapped = mapping.get(spectrum_id)
        candidates = candidates_by_id.get(spectrum_id, [])
        top_row = top_by_id.get(spectrum_id)
        tool_error = errors_by_id.get(spectrum_id)
        status = input_row["status"]
        reason = input_row["reason_code"]
        top_candidates: list[dict[str, str]] = []

        if status == "ready":
            if tool_error is not None:
                status = "tool_error"
                reason = "TOOL_REPORTED_ERROR"
            elif mapped is None or top_row is None:
                status = "tool_error"
                reason = "MISSING_TOOL_OUTPUT"
            else:
                reason = candidate_error(candidates, top_row, mapped, expected)
                status = "tool_error" if reason else "success"
                if status == "success":
                    best_score = decimal_score(candidates[0]["Score"])
                    top_candidates = [
                        row
                        for row in candidates
                        if decimal_score(row["Score"]) == best_score
                    ]

        top_site_sets = "|".join(row["PhosphoSites"] for row in top_candidates)
        top_score = top_candidates[0]["Score"] if top_candidates else ""
        top_site_scores = ""
        if top_row is not None:
            top_site_scores = ";".join(
                value
                for key, value in top_row.items()
                if key.startswith("SiteScore") and value and value != "\\N"
            )

        for row in candidates:
            is_top = row in top_candidates
            normalized = {
                "spectrum_id": spectrum_id,
                "tool": "AScorePro-MOB-benchmark-patched",
                "tool_version": args.tool_version,
                "parameter_set_id": args.parameter_set_id,
                "candidate_sites": row["PhosphoSites"],
                "candidate_rank": row["CandidateRank"],
                "raw_score": row["Score"],
                "ions_matched": row["IonsMatched"],
                "ions_total": row["IonsTotal"],
                "generator_index": row["GeneratorIndex"],
                "is_top_tie": str(is_top).lower(),
                "status": status,
                "reason_code": reason,
            }
            normalized_candidates.append(normalized)
            if is_top:
                normalized_top.append(
                    {
                        **normalized,
                        "site_scores": top_site_scores,
                    }
                )

        scored = int(top_row["PeptidesScored"]) if top_row else 0
        exported = len(candidates)
        summary = {
            "spectrum_id": spectrum_id,
            "tool": "AScorePro-MOB-benchmark-patched",
            "tool_version": args.tool_version,
            "parameter_set_id": args.parameter_set_id,
            "peptide_sequence": mapped["peptide_sequence"] if mapped else "",
            "n_phospho": mapped["n_phospho"] if mapped else "",
            "candidate_combination_count": expected,
            "scored_candidate_count": scored,
            "exported_candidate_count": exported,
            "top_tie_count": len(top_candidates),
            "top_isoform_sets": top_site_sets,
            "top_score": top_score,
            "status": status,
            "reason_code": reason,
        }
        summaries.append(summary)
        coverage.append(
            {
                "spectrum_id": spectrum_id,
                "expected_candidate_count": expected,
                "scored_candidate_count": scored,
                "exported_candidate_count": exported,
                "top_tie_count": len(top_candidates),
                "status": status,
                "reason_code": reason,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output_dir / "candidates.tsv", normalized_candidates, CANDIDATE_FIELDS)
    write_tsv(args.output_dir / "top_predictions.tsv", normalized_top, TOP_FIELDS)
    write_tsv(args.output_dir / "localization_summary.tsv", summaries, SUMMARY_FIELDS)
    write_tsv(args.output_dir / "coverage.tsv", coverage, COVERAGE_FIELDS)
    write_tsv(args.output_dir / "tool_errors.tsv", normalized_errors, ERROR_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--top-output", type=Path, required=True)
    parser.add_argument("--candidate-output", type=Path, required=True)
    parser.add_argument("--error-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tool-version", default="v0.1.11+benchmark-v1")
    parser.add_argument("--parameter-set-id", required=True)
    parse(parser.parse_args())


if __name__ == "__main__":
    main()
