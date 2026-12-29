#!/usr/bin/env python3
"""Prepare truth-independent AScorePro input for a benchmark manifest."""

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
import math
import re
from pathlib import Path

from adapters.ascorepro.common import (
    annotated_sequence,
    parse_other_modifications,
    parse_positions,
    read_tsv,
    write_tsv,
)


MAPPING_FIELDS = [
    "spectrum_id",
    "native_scan",
    "peptide_sequence",
    "n_phospho",
    "candidate_sites",
    "candidate_combination_count",
    "input_annotated_peptide",
]

COVERAGE_FIELDS = [
    "spectrum_id",
    "native_scan",
    "candidate_site_count",
    "candidate_combination_count",
    "status",
    "reason_code",
    "detail",
]


def validate_row(row: dict[str, str], max_peptides: int) -> dict:
    sequence = row["peptide_sequence"]
    sites = parse_positions(row["candidate_sites"])
    n_phospho = int(row["n_phospho"])
    all_sty = tuple(index for index, aa in enumerate(sequence, 1) if aa in "STY")
    count = math.comb(len(sites), n_phospho) if 0 <= n_phospho <= len(sites) else 0
    result = {
        "row": row,
        "spectrum_id": row["spectrum_id"],
        "native_scan": int(row["native_scan"]),
        "peptide_sequence": sequence,
        "n_phospho": n_phospho,
        "candidate_sites": sites,
        "candidate_site_count": len(sites),
        "candidate_combination_count": count,
        "status": "ready",
        "reason_code": "",
        "detail": "",
    }
    if not sequence or not re.fullmatch(r"[A-Z]+", sequence):
        result.update(status="unsupported", reason_code="INVALID_SEQUENCE")
    elif sites != all_sty:
        result.update(
            status="unsupported",
            reason_code="CANDIDATE_SPACE_NOT_ALL_STY",
            detail="AScorePro enumerates every STY position",
        )
    elif n_phospho <= 0 or n_phospho > len(sites):
        result.update(status="unsupported", reason_code="INVALID_PHOSPHO_COUNT")
    elif count > max_peptides:
        result.update(
            status="unsupported",
            reason_code="MAX_PEPTIDES_EXCEEDED",
            detail=f"{count}>{max_peptides}",
        )
    return result


def make_options(
    scans: str,
    output: str,
    peptides: str,
    max_peptides: int,
    candidate_output: str = "",
    error_output: str = "",
) -> dict:
    options = {
        "scans": scans,
        "ion_series": ["b", "y", "nB", "nY"],
        "diff_mods": [
            {
                "residues": "M",
                "symbol": "*",
                "mass": 15.994915,
                "n-term": False,
                "c-term": False,
            },
            {
                "residues": "STY",
                "symbol": "#",
                "mass": 79.96633,
                "n-term": False,
                "c-term": False,
            },
        ],
        "static_mods": [],
        "neutral_loss": {"mass": -97.9769, "residues": "ST"},
        "peak_depth": 0,
        "max_peak_depth": 50,
        "tolerance": 0.3,
        "units": "Da",
        "window": 70,
        "max_diff": 5,
        "low_mass_cutoff": True,
        "deisotope_type": "",
        "filter_low_intensity": 0,
        "no_cterm": True,
        "use_mob_score": True,
        "use_delta_ascore": True,
        "symbol": "#",
        "residues": "STY",
        "out": output,
        "peptides": "",
        "max_peptides": max_peptides,
        "mz": 0,
        "peptide": "",
        "scan": 0,
        "peptides_file": peptides,
    }
    if candidate_output:
        options["candidate_out"] = candidate_output
    if error_output:
        options["error_out"] = error_output
    for residue,symbol,mass in [("C","@",57.021464),("K","!",8.014199),("R","^",10.008269)]:
        options["diff_mods"].append({"residues":residue,"symbol":symbol,"mass":mass,"n-term":False,"c-term":False})
    return options


def prepare(args: argparse.Namespace) -> None:
    rows = read_tsv(args.manifest)
    if not rows:
        raise ValueError("manifest is empty")
    ids = [row["spectrum_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate spectrum_id values")

    validated = [validate_row(row, args.max_peptides) for row in rows]
    peptide_rows: list[dict] = []
    mapping_rows: list[dict] = []
    for item in validated:
        if item["status"] != "ready":
            continue
        try:
            other_mods = parse_other_modifications(item["row"]["other_modifications"])
            annotated = annotated_sequence(
                item["peptide_sequence"],
                item["candidate_sites"][: item["n_phospho"]],
                other_mods,
            )
        except (KeyError, TypeError, ValueError) as error:
            item.update(
                status="unsupported",
                reason_code="UNSUPPORTED_MODIFICATION",
                detail=str(error),
            )
            continue

        peptide_rows.append(
            {
                "ID": item["spectrum_id"],
                "scan": item["native_scan"],
                "peptide": annotated,
                "precursor_mz": item["row"]["precursor_mz"],
            }
        )
        mapping_rows.append(
            {
                **item,
                "candidate_sites": ";".join(map(str, item["candidate_sites"])),
                "input_annotated_peptide": annotated,
            }
        )

    if not peptide_rows:
        raise RuntimeError("no PSM is eligible for AScorePro input")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(
        args.output_dir / "peptides.tsv",
        peptide_rows,
        ["ID", "scan", "peptide", "precursor_mz"],
    )
    write_tsv(args.output_dir / "input_mapping.tsv", mapping_rows, MAPPING_FIELDS)
    write_tsv(args.output_dir / "input_coverage.tsv", validated, COVERAGE_FIELDS)
    options = make_options(
        args.scans_path,
        args.tool_output_path,
        args.tool_peptides_path,
        args.max_peptides,
        args.tool_candidate_output_path,
        args.tool_error_output_path,
    )
    (args.output_dir / "options.json").write_text(json.dumps(options, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scans-path", required=True)
    parser.add_argument("--tool-output-path", required=True)
    parser.add_argument("--tool-peptides-path", required=True)
    parser.add_argument("--tool-candidate-output-path", default="")
    parser.add_argument("--tool-error-output-path", default="")
    parser.add_argument("--max-peptides", type=int, default=1000)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
