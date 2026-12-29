#!/usr/bin/env python3
"""Validate PTMProphet pepXML output and normalize site probabilities."""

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
import itertools
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree as ET

from adapters.ptmprophet.common import parse_positions, read_tsv, write_tsv


SITE_FIELDS = [
    "spectrum_id",
    "tool",
    "tool_version",
    "parameter_set_id",
    "position",
    "residue",
    "probability",
    "oscore",
    "mscore",
    "direct_oscore",
    "direct_mscore",
    "cterm_score",
    "nterm_score",
    "shift",
    "is_in_top_isoform",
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
    "candidate_site_count",
    "observed_site_count",
    "ptm",
    "ptm_peptide",
    "top_isoform_sets",
    "top_probability",
    "runner_up_probability",
    "probability_margin",
    "top_tie_count",
    "site_probability_sum",
    "status",
    "reason_code",
]

COVERAGE_FIELDS = [
    "spectrum_id",
    "expected_site_count",
    "observed_site_count",
    "status",
    "reason_code",
]


def probability(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"invalid probability: {value!r}") from error
    if not parsed.is_finite() or parsed < 0 or parsed > 1:
        raise ValueError(f"probability outside [0,1]: {value!r}")
    return parsed


def top_isoforms(
    site_rows: list[dict[str, str]], n_phospho: int
) -> tuple[list[tuple[int, ...]], Decimal, Decimal | None]:
    ranked = sorted(
        site_rows,
        key=lambda row: (-probability(row["probability"]), int(row["position"])),
    )
    if n_phospho <= 0 or n_phospho > len(ranked):
        raise ValueError("invalid phospho count for PTMProphet result")
    cutoff = probability(ranked[n_phospho - 1]["probability"])
    mandatory = [
        int(row["position"])
        for row in ranked
        if probability(row["probability"]) > cutoff
    ]
    boundary = [
        int(row["position"])
        for row in ranked
        if probability(row["probability"]) == cutoff
    ]
    choose = n_phospho - len(mandatory)
    isoforms = sorted(
        tuple(sorted(mandatory + list(selected)))
        for selected in itertools.combinations(boundary, choose)
    )
    below = [
        probability(row["probability"])
        for row in ranked
        if probability(row["probability"]) < cutoff
    ]
    runner_up = max(below) if below else None
    return isoforms, cutoff, runner_up


def parse(args: argparse.Namespace) -> None:
    mapping_rows = read_tsv(args.input_dir / "input_mapping.tsv")
    input_coverage = read_tsv(args.input_dir / "input_coverage.tsv")
    mapping = {row["spectrum_name"]: row for row in mapping_rows}
    if len(mapping) != len(mapping_rows):
        raise ValueError("input mapping contains duplicate spectrum names")

    root = ET.parse(args.output_pepxml).getroot()
    observed: dict[str, tuple[str, str, list[dict[str, str]]]] = {}
    for query in root.findall(".//{*}spectrum_query"):
        spectrum_name = query.attrib["spectrum"]
        if spectrum_name not in mapping:
            raise ValueError(f"PTMProphet output contains unknown spectrum {spectrum_name}")
        if spectrum_name in observed:
            raise ValueError(f"PTMProphet output contains duplicate spectrum {spectrum_name}")
        selected = []
        for analysis in query.findall(".//{*}analysis_result"):
            if analysis.attrib.get("analysis") != "ptmprophet":
                continue
            for result in analysis.findall("{*}ptmprophet_result"):
                if result.attrib.get("ptm") == args.ptm_name:
                    selected.append(result)
        if len(selected) > 1:
            raise ValueError(f"multiple target PTM results for {spectrum_name}")
        if not selected:
            observed[spectrum_name] = ("", "", [])
            continue
        result = selected[0]
        rows = [dict(node.attrib) for node in result.findall("{*}mod_aminoacid_probability")]
        observed[spectrum_name] = (
            result.attrib.get("ptm", ""),
            result.attrib.get("ptm_peptide", ""),
            rows,
        )

    normalized_sites = []
    summaries = []
    coverage = []
    mapping_by_id = {row["spectrum_id"]: row for row in mapping_rows}

    for input_row in input_coverage:
        spectrum_id = input_row["spectrum_id"]
        mapped = mapping_by_id.get(spectrum_id)
        expected_sites = parse_positions(mapped["candidate_sites"]) if mapped else ()
        expected_count = len(expected_sites)
        status = input_row["status"]
        reason = input_row["reason_code"]
        ptm = ""
        ptm_peptide = ""
        site_rows: list[dict[str, str]] = []
        isoforms: list[tuple[int, ...]] = []
        top_probability: Decimal | None = None
        runner_up: Decimal | None = None
        site_sum: Decimal | None = None

        if status == "ready":
            if mapped is None or mapped["spectrum_name"] not in observed:
                status, reason = "tool_error", "MISSING_SPECTRUM_OUTPUT"
            else:
                ptm, ptm_peptide, site_rows = observed[mapped["spectrum_name"]]
                positions = tuple(sorted(int(row["position"]) for row in site_rows))
                if not site_rows:
                    status, reason = "tool_error", "MISSING_TARGET_PTM_RESULT"
                elif len(positions) != len(set(positions)):
                    status, reason = "tool_error", "DUPLICATE_SITE_PROBABILITY"
                elif positions != expected_sites:
                    status, reason = "tool_error", "INCOMPLETE_CANDIDATE_SITES"
                else:
                    try:
                        values = [probability(row["probability"]) for row in site_rows]
                        site_sum = sum(values, Decimal(0))
                        n_phospho = int(mapped["n_phospho"])
                        if not math.isclose(
                            float(site_sum), float(n_phospho), rel_tol=0.0, abs_tol=0.02
                        ):
                            status, reason = "tool_error", "SITE_PROBABILITY_SUM_MISMATCH"
                        else:
                            isoforms, top_probability, runner_up = top_isoforms(
                                site_rows, n_phospho
                            )
                            status = "ambiguous" if len(isoforms) > 1 else "success"
                            reason = "TIED_TOP_SITE_PROBABILITY" if len(isoforms) > 1 else ""
                    except ValueError:
                        status, reason = "tool_error", "INVALID_SITE_PROBABILITY"

        top_positions = {position for sites in isoforms for position in sites}
        if mapped:
            sequence = mapped["peptide_sequence"]
            for row in sorted(site_rows, key=lambda item: int(item["position"])):
                position = int(row["position"])
                normalized_sites.append(
                    {
                        "spectrum_id": spectrum_id,
                        "tool": "PTMProphet",
                        "tool_version": args.tool_version,
                        "parameter_set_id": args.parameter_set_id,
                        "position": position,
                        "residue": sequence[position - 1],
                        "probability": row["probability"],
                        "oscore": row.get("oscore", ""),
                        "mscore": row.get("mscore", ""),
                        "direct_oscore": row.get("direct_oscore", ""),
                        "direct_mscore": row.get("direct_mscore", ""),
                        "cterm_score": row.get("cterm_score", ""),
                        "nterm_score": row.get("nterm_score", ""),
                        "shift": row.get("shift", ""),
                        "is_in_top_isoform": str(position in top_positions).lower(),
                        "status": status,
                        "reason_code": reason,
                    }
                )

        summaries.append(
            {
                "spectrum_id": spectrum_id,
                "tool": "PTMProphet",
                "tool_version": args.tool_version,
                "parameter_set_id": args.parameter_set_id,
                "peptide_sequence": mapped["peptide_sequence"] if mapped else input_row["peptide_sequence"],
                "n_phospho": mapped["n_phospho"] if mapped else input_row["n_phospho"],
                "candidate_site_count": expected_count,
                "observed_site_count": len(site_rows),
                "ptm": ptm,
                "ptm_peptide": ptm_peptide,
                "top_isoform_sets": "|".join(
                    ";".join(map(str, sites)) for sites in isoforms
                ),
                "top_probability": str(top_probability) if top_probability is not None else "",
                "runner_up_probability": str(runner_up) if runner_up is not None else "",
                "probability_margin": (
                    str(top_probability - runner_up)
                    if top_probability is not None and runner_up is not None
                    else ""
                ),
                "top_tie_count": len(isoforms),
                "site_probability_sum": str(site_sum) if site_sum is not None else "",
                "status": status,
                "reason_code": reason,
            }
        )
        coverage.append(
            {
                "spectrum_id": spectrum_id,
                "expected_site_count": expected_count,
                "observed_site_count": len(site_rows),
                "status": status,
                "reason_code": reason,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output_dir / "site_probabilities.tsv", normalized_sites, SITE_FIELDS)
    write_tsv(args.output_dir / "localization_summary.tsv", summaries, SUMMARY_FIELDS)
    write_tsv(args.output_dir / "coverage.tsv", coverage, COVERAGE_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-pepxml", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tool-version", default="TPP-6.2.0-Nacreous-202302171444")
    parser.add_argument("--parameter-set-id", required=True)
    parser.add_argument("--ptm-name", default="STY:79.966331:-97.976896")
    parse(parser.parse_args())


if __name__ == "__main__":
    main()
