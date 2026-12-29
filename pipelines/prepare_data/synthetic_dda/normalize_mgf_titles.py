#!/usr/bin/env python3
"""MSFragger-compatible TITLE rewrite.

Spectra without CHARGE= (common for mzXML→MGF deposits where precursorCharge
is absent) are retained: MSFragger then applies its precursor_charge range.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

CHARGE_RE = re.compile(r"(-?\d+)")
TITLE_CHARGE_RE = re.compile(r"\.(\d+)\s*(?:File:|$)")


def normalize_titles(
    source: Path,
    destination: Path,
    raw_file: str,
    min_charge: int | None = None,
    max_charge: int | None = None,
) -> dict[str, object]:
    raw_stem = Path(raw_file).stem
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    spectrum_count = 0
    source_spectrum_count = 0
    excluded_spectrum_count = 0
    charge_inferred_count = 0
    charge_missing_count = 0
    seen_scans: set[int] = set()
    source_charge_counts: Counter[int] = Counter()
    retained_charge_counts: Counter[int] = Counter()

    with source.open("r", encoding="utf-8", errors="replace") as reader, temporary.open(
        "w", encoding="ascii", newline="\n"
    ) as writer:
        block: list[str] = []
        in_block = False

        def write_block(lines: list[str]) -> None:
            nonlocal source_spectrum_count, spectrum_count, excluded_spectrum_count
            nonlocal charge_inferred_count, charge_missing_count
            scans = [line.split("=", 1)[1] for line in lines if line.startswith("SCANS=")]
            charges = [line.split("=", 1)[1] for line in lines if line.startswith("CHARGE=")]
            titles = [line for line in lines if line.startswith("TITLE=")]
            source_spectrum_count += 1
            if len(scans) != 1:
                excluded_spectrum_count += 1
                return
            try:
                scan = int(scans[0])
            except ValueError:
                excluded_spectrum_count += 1
                return
            charge: int | None = None
            if len(charges) == 1:
                charge_match = CHARGE_RE.search(charges[0])
                if charge_match is not None:
                    charge = int(charge_match.group(1))
            if charge is None or charge == 0:
                # Fallback: TITLE like run.scan.scan.charge
                for title_line in titles:
                    title_match = TITLE_CHARGE_RE.search(title_line)
                    if title_match is None:
                        continue
                    inferred = int(title_match.group(1))
                    if inferred > 0:
                        charge = inferred
                        charge_inferred_count += 1
                        break
            if charge is None or charge == 0:
                charge_missing_count += 1
                charge = 0
            if scan in seen_scans:
                excluded_spectrum_count += 1
                return
            seen_scans.add(scan)
            source_charge_counts[charge] += 1
            # Only apply charge-window filters when a real charge is known.
            if charge > 0:
                if min_charge is not None and charge < min_charge:
                    excluded_spectrum_count += 1
                    return
                if max_charge is not None and charge > max_charge:
                    excluded_spectrum_count += 1
                    return
            retained_charge_counts[charge] += 1
            title_charge = charge if charge > 0 else 0
            title = (
                f'TITLE={raw_stem}.{scan}.{scan}.{title_charge} File:"{raw_file}", '
                f'NativeID:"controllerType=0 controllerNumber=1 scan={scan}"'
            )
            replaced = False
            wrote_charge = False
            lo = min_charge or 2
            hi = max_charge or 6
            charge_text = " and ".join(f"{z}+" for z in range(lo, hi + 1))
            for line in lines:
                if line.startswith("TITLE="):
                    if not replaced:
                        writer.write(title + "\n")
                        replaced = True
                    continue
                if line.startswith("CHARGE="):
                    wrote_charge = True
                if line == "BEGIN IONS" and not titles:
                    writer.write(line + "\n")
                    writer.write(title + "\n")
                    replaced = True
                    continue
                # Inject multi-charge before peaks / END when deposit has no CHARGE=.
                if (
                    not wrote_charge
                    and charge == 0
                    and (line == "END IONS" or (line and line[0].isdigit()))
                ):
                    writer.write(f"CHARGE={charge_text}\n")
                    wrote_charge = True
                writer.write(line + "\n")
            spectrum_count += 1

        for raw_line in reader:
            line = raw_line.rstrip("\r\n")
            if line == "BEGIN IONS":
                block = [line]
                in_block = True
                continue
            if not in_block:
                continue
            block.append(line)
            if line == "END IONS":
                write_block(block)
                block = []
                in_block = False

    os.replace(temporary, destination)
    return {
        "raw_file": raw_file,
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "spectrum_count": spectrum_count,
        "source_spectrum_count": source_spectrum_count,
        "excluded_spectrum_count": excluded_spectrum_count,
        "charge_inferred_count": charge_inferred_count,
        "charge_missing_count": charge_missing_count,
        "source_charge_counts": dict(source_charge_counts),
        "retained_charge_counts": dict(retained_charge_counts),
    }
