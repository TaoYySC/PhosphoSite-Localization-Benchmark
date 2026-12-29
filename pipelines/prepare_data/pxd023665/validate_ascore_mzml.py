#!/usr/bin/env python3
"""Validate an mzML against the encoding and scan requirements of AScorePro."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET


NO_COMPRESSION = "MS:1000576"
ZLIB_COMPRESSION = "MS:1000574"
FLOAT64 = "MS:1000523"
SCAN_PATTERN = re.compile(r"(?:^|\s)scan=(\d+)(?:\s|$)")


def required_scans(peptides: Path) -> set[int]:
    with peptides.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        if rows.fieldnames is None or "scan" not in rows.fieldnames:
            raise ValueError(f"AScorePro peptide table lacks a scan column: {peptides}")
        scans = {int(row["scan"]) for row in rows}
    if not scans:
        raise ValueError(f"AScorePro peptide table has no scans: {peptides}")
    return scans


def scan_ids(mzml: Path) -> tuple[int, set[int]]:
    spectra = 0
    scans: set[int] = set()
    for _event, element in ET.iterparse(mzml, events=("end",)):
        if element.tag.rsplit("}", 1)[-1] == "spectrum":
            spectra += 1
            match = SCAN_PATTERN.search(element.attrib.get("id", ""))
            if not match:
                raise ValueError(f"spectrum lacks a native scan ID in reference mzML: {mzml}")
            scan = int(match.group(1))
            if scan in scans:
                raise ValueError(f"duplicate native scan ID {scan} in reference mzML: {mzml}")
            scans.add(scan)
            element.clear()
    if not spectra:
        raise ValueError(f"reference mzML has no spectra: {mzml}")
    return spectra, scans


def validate(mzml: Path, peptides: Path, reference_mzml: Path | None = None) -> dict[str, object]:
    wanted = required_scans(peptides)
    observed: set[int] = set()
    duplicate_scans: set[int] = set()
    spectra = 0
    binary_arrays = 0
    zlib_arrays = 0
    non_64_bit_arrays = 0
    arrays_without_no_compression = 0
    root_name = ""

    for event, element in ET.iterparse(mzml, events=("start", "end")):
        name = element.tag.rsplit("}", 1)[-1]
        if event == "start" and not root_name:
            root_name = name
        if event != "end":
            continue
        if name == "binaryDataArray":
            binary_arrays += 1
            accessions = {
                child.attrib.get("accession", "")
                for child in element.iter()
                if child.tag.rsplit("}", 1)[-1] == "cvParam"
            }
            zlib_arrays += ZLIB_COMPRESSION in accessions
            arrays_without_no_compression += NO_COMPRESSION not in accessions
            non_64_bit_arrays += FLOAT64 not in accessions
        elif name == "spectrum":
            spectra += 1
            match = SCAN_PATTERN.search(element.attrib.get("id", ""))
            if match:
                scan = int(match.group(1))
                if scan in observed:
                    duplicate_scans.add(scan)
                observed.add(scan)
            element.clear()
        elif name not in {"binary", "cvParam"}:
            element.clear()

    missing = sorted(wanted - observed)
    failures = []
    if root_name not in {"mzML", "indexedmzML"} or spectra == 0 or binary_arrays == 0:
        failures.append("not a complete, non-empty mzML document")
    if zlib_arrays:
        failures.append(
            f"found {zlib_arrays} zlib-compressed binary arrays ({ZLIB_COMPRESSION}); "
            f"AScorePro requires {NO_COMPRESSION}"
        )
    if arrays_without_no_compression:
        failures.append(f"{arrays_without_no_compression} binary arrays lack {NO_COMPRESSION}")
    if non_64_bit_arrays:
        failures.append(f"{non_64_bit_arrays} binary arrays are not 64-bit float ({FLOAT64})")
    if duplicate_scans:
        failures.append(f"duplicate native scan IDs: {sorted(duplicate_scans)[:10]}")
    if missing:
        failures.append(
            f"{len(missing)} required AScorePro scans are absent; first missing scans: {missing[:10]}"
        )
    reference_spectra = None
    if reference_mzml is not None:
        reference_spectra, reference_scans = scan_ids(reference_mzml)
        absent_from_new = sorted(reference_scans - observed)
        added_to_new = sorted(observed - reference_scans)
        if spectra != reference_spectra or absent_from_new or added_to_new:
            failures.append(
                "native scan IDs differ from the original indexed mzML "
                f"(reference spectra={reference_spectra}, new spectra={spectra}, "
                f"first absent={absent_from_new[:10]}, first added={added_to_new[:10]})"
            )
    if failures:
        raise ValueError(f"AScorePro mzML preflight failed for {mzml}: " + "; ".join(failures))

    return {
        "status": "pass",
        "mzml": str(mzml.resolve()),
        "peptides": str(peptides.resolve()),
        "root_element": root_name,
        "spectra": spectra,
        "binary_arrays": binary_arrays,
        "binary_encoding": "64-bit float",
        "compression": "none",
        "required_scans": len(wanted),
        "required_scans_found": len(wanted),
        "required_scans_missing": 0,
        "native_scan_ids_unique": True,
        "reference_mzml": str(reference_mzml.resolve()) if reference_mzml else "",
        "reference_spectra": reference_spectra if reference_spectra is not None else "",
        "reference_native_scan_ids_match": reference_mzml is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mzml", type=Path, required=True)
    parser.add_argument("--peptides", type=Path, required=True)
    parser.add_argument("--reference-mzml", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not args.mzml.is_file() or not args.mzml.stat().st_size:
        raise FileNotFoundError(f"missing or empty AScorePro mzML: {args.mzml}")
    if args.reference_mzml and not args.reference_mzml.is_file():
        raise FileNotFoundError(f"missing original indexed mzML: {args.reference_mzml}")
    result = validate(args.mzml, args.peptides, args.reference_mzml)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
