#!/usr/bin/env python3
"""Create a strict phosphoRS XML input from a frozen benchmark manifest."""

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
import math
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from adapters.phosphors.common import (
    parse_other_modifications,
    parse_positions,
    read_tsv,
    scan_from_title,
    write_tsv,
)


MAPPING_FIELDS = [
    "spectrum_id",
    "spectrum_numeric_id",
    "peptide_id",
    "spectrum_name",
    "native_scan",
    "peptide_sequence",
    "charge",
    "n_phospho",
    "candidate_sites",
    "candidate_combination_count",
    "modification_info",
]

COVERAGE_FIELDS = [
    "spectrum_id",
    "native_scan",
    "peptide_sequence",
    "n_phospho",
    "candidate_site_count",
    "candidate_combination_count",
    "status",
    "reason_code",
    "detail",
]


def parse_mgf(path: Path, requested_scans: set[int]) -> dict[int, list[tuple[str, str]]]:
    spectra: dict[int, list[tuple[str, str]]] = {}
    in_block = False
    scan: int | None = None
    title = ""
    peaks: list[tuple[str, str]] = []

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "BEGIN IONS":
                if in_block:
                    raise ValueError("nested BEGIN IONS in MGF")
                in_block = True
                scan = None
                title = ""
                peaks = []
                continue
            if not in_block:
                continue
            if line.startswith("TITLE="):
                title = line.split("=", 1)[1]
            elif line.startswith("SCANS="):
                scan = int(line.split("=", 1)[1])
            elif line == "END IONS":
                if scan is None:
                    scan = scan_from_title(title)
                if scan in requested_scans:
                    if scan in spectra:
                        raise ValueError(f"duplicate MGF scan {scan}")
                    spectra[scan] = peaks
                in_block = False
            elif re.match(r"^[0-9]", line):
                values = line.split()
                if len(values) >= 2:
                    peaks.append((values[0], values[1]))

    return spectra


def validate_row(row: dict[str, str], max_isoforms: int, max_ptm: int) -> dict:
    spectrum_id = row["spectrum_id"]
    sequence = row["peptide_sequence"]
    scan = int(row["native_scan"])
    n_phospho = int(row["n_phospho"])
    candidate_sites = parse_positions(row["candidate_sites"])
    all_sty = tuple(index for index, aa in enumerate(sequence, 1) if aa in "STY")
    combination_count = (
        math.comb(len(candidate_sites), n_phospho)
        if 0 <= n_phospho <= len(candidate_sites)
        else 0
    )
    result = {
        "spectrum_id": spectrum_id,
        "native_scan": scan,
        "peptide_sequence": sequence,
        "n_phospho": n_phospho,
        "candidate_sites": candidate_sites,
        "candidate_site_count": len(candidate_sites),
        "candidate_combination_count": combination_count,
        "status": "ready",
        "reason_code": "",
        "detail": "",
        "row": row,
    }
    if not sequence or not re.fullmatch(r"[A-Z]+", sequence):
        result.update(status="unsupported", reason_code="INVALID_SEQUENCE")
    elif candidate_sites != all_sty:
        result.update(
            status="unsupported",
            reason_code="CANDIDATE_SPACE_NOT_ALL_STY",
            detail="phosphoRS cannot restrict localization to a subset of STY positions",
        )
    elif n_phospho <= 0 or n_phospho > len(candidate_sites):
        result.update(status="unsupported", reason_code="INVALID_PHOSPHO_COUNT")
    elif n_phospho > max_ptm:
        result.update(status="unsupported", reason_code="MAX_PTM_EXCEEDED")
    elif combination_count > max_isoforms:
        result.update(
            status="unsupported",
            reason_code="ISOFORM_CAP_EXCEEDED",
            detail=f"{combination_count}>{max_isoforms}",
        )
    return result


def modification_string(
    sequence: str,
    n_phospho: int,
    candidate_sites: tuple[int, ...],
    other_modifications: list[tuple[int, str]],
    fixed_carbamidomethyl_c: bool,
) -> str:
    symbols = ["0"] * len(sequence)

    for position, name in other_modifications:
        if position < 1 or position > len(sequence):
            raise ValueError(f"modification position {position} outside peptide")
        definitions = {
            "oxidation": ("M", "2"), "oxidation[m]": ("M", "2"),
            "carbamidomethyl": ("C", "3"), "carbamidomethyl[c]": ("C", "3"),
            "label:13c(6)15n(2)": ("K", "4"),
            "label:13c(6)15n(4)": ("R", "5"),
        }
        if name.lower() not in definitions:
            raise ValueError(f"unsupported non-phospho modification: {name}")
        residue, symbol = definitions[name.lower()]
        if sequence[position - 1] != residue:
            raise ValueError(f"{name} at non-{residue} position {position}")
        if symbols[position - 1] != "0":
            raise ValueError(f"conflicting fixed modifications at {position}")
        symbols[position - 1] = symbol

    if fixed_carbamidomethyl_c:
        for position, aa in enumerate(sequence, 1):
            if aa == "C":
                if symbols[position - 1] != "0":
                    raise ValueError(f"conflicting modification at C{position}")
                symbols[position - 1] = "3"

    # phosphoRS only needs the phospho count here; it enumerates every STY isoform.
    # Use the first sites deterministically so search-engine localization is not used.
    for position in candidate_sites[:n_phospho]:
        if symbols[position - 1] != "0":
            raise ValueError(f"conflicting phosphorylation at position {position}")
        symbols[position - 1] = "1"

    return "0." + "".join(symbols) + ".0"


def prepare(args: argparse.Namespace) -> None:
    manifest_rows = read_tsv(args.manifest)
    if not manifest_rows:
        raise ValueError("manifest is empty")
    spectrum_ids = [row["spectrum_id"] for row in manifest_rows]
    if len(spectrum_ids) != len(set(spectrum_ids)):
        raise ValueError("manifest contains duplicate spectrum_id values")

    validated = [validate_row(row, args.max_isoforms, args.max_ptm) for row in manifest_rows]
    requested_scans = {
        item["native_scan"] for item in validated if item["status"] == "ready"
    }
    spectra = parse_mgf(args.mgf, requested_scans)
    for item in validated:
        if item["status"] == "ready" and item["native_scan"] not in spectra:
            item.update(status="missing_spectrum", reason_code="MGF_SCAN_NOT_FOUND")

    ready = [item for item in validated if item["status"] == "ready"]
    if not ready:
        raise RuntimeError("no PSM is eligible for phosphoRS input")

    global_max_isoforms = max(item["candidate_combination_count"] for item in ready)
    root = ET.Element("phosphoRSInput")
    ET.SubElement(root, "MassTolerance", Value=str(args.mass_tolerance))
    ET.SubElement(root, "Phosphorylation", Symbol="1")
    ET.SubElement(root, "MaxIsoformCount", Value=str(global_max_isoforms))
    ET.SubElement(root, "MaxPTMCount", Value=str(args.max_ptm))
    ET.SubElement(root, "ScoreNeutralLoss", Value=str(args.neutral_loss).lower())
    spectra_node = ET.SubElement(root, "Spectra")

    mapping_rows = []
    for numeric_id, item in enumerate(ready, 1):
        row = item["row"]
        sequence = item["peptide_sequence"]
        try:
            other_modifications = parse_other_modifications(row["other_modifications"])
            mod_string = modification_string(
                sequence,
                item["n_phospho"],
                item["candidate_sites"],
                other_modifications,
                args.fixed_carbamidomethyl_c,
            )
        except (KeyError, TypeError, ValueError) as error:
            item.update(
                status="unsupported",
                reason_code="UNSUPPORTED_MODIFICATION",
                detail=str(error),
            )
            continue

        charge = int(float(row["charge"]))
        activation = row.get("fragmentation", "HCD") or "HCD"
        spectrum = ET.SubElement(
            spectra_node,
            "Spectrum",
            ID=str(numeric_id),
            Name=item["spectrum_id"],
            PrecursorCharge=str(charge),
            ActivationTypes=activation,
        )
        ET.SubElement(spectrum, "Peaks").text = ",".join(
            f"{mz}:{intensity}" for mz, intensity in spectra[item["native_scan"]]
        )
        identified = ET.SubElement(spectrum, "IdentifiedPhosphorPeptides")
        ET.SubElement(
            identified,
            "Peptide",
            ID=str(numeric_id),
            Sequence=sequence,
            ModificationInfo=mod_string,
        )
        mapping_rows.append(
            {
                "spectrum_id": item["spectrum_id"],
                "spectrum_numeric_id": numeric_id,
                "peptide_id": numeric_id,
                "spectrum_name": item["spectrum_id"],
                "native_scan": item["native_scan"],
                "peptide_sequence": sequence,
                "charge": charge,
                "n_phospho": item["n_phospho"],
                "candidate_sites": ";".join(map(str, item["candidate_sites"])),
                "candidate_combination_count": item["candidate_combination_count"],
                "modification_info": mod_string,
            }
        )

    if not mapping_rows:
        raise RuntimeError("all eligible PSMs failed modification encoding")

    mod_infos = ET.SubElement(root, "ModificationInfos")
    modifications = [
        ("1", "1:Phospho:Phospho:79.966331:PhosphoLoss:97.976896:STY"),
        ("2", "2:Oxidation:Oxidation:15.994919:null:0:M"),
        ("3", "3:Carbamidomethyl:Carbamidomethyl:57.021464:null:0:C"),
        ("4", "4:HeavyK:HeavyK:8.014199:null:0:K"),
        ("5", "5:HeavyR:HeavyR:10.008269:null:0:R"),
    ]
    for symbol, value in modifications:
        ET.SubElement(mod_infos, "ModificationInfo", Symbol=symbol, Value=value)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(
        args.output_dir / "input.xml",
        encoding="utf-8",
        xml_declaration=True,
    )
    write_tsv(args.output_dir / "input_mapping.tsv", mapping_rows, MAPPING_FIELDS)
    coverage_rows = [
        {
            key: item.get(key, "")
            for key in COVERAGE_FIELDS
        }
        for item in validated
    ]
    write_tsv(args.output_dir / "input_coverage.tsv", coverage_rows, COVERAGE_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mgf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mass-tolerance", type=float, default=0.02)
    parser.add_argument("--max-isoforms", type=int, default=200)
    parser.add_argument("--max-ptm", type=int, default=20)
    parser.add_argument("--neutral-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--fixed-carbamidomethyl-c",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Encode carbamidomethyl on every cysteine. Disabled by default so "
            "only modifications explicitly represented in the manifest are used."
        ),
    )
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
