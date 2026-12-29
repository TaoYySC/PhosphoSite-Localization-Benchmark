#!/usr/bin/env python3
"""Create an MSFragger-compatible MGF copy by rewriting TITLE fields only."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import re
from pathlib import Path


CHARGE_RE = re.compile(r"(-?\d+)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_titles(
    source: Path,
    destination: Path,
    raw_file: str,
    min_charge: int | None = None,
    max_charge: int | None = None,
) -> dict[str, object]:
    if min_charge is not None and max_charge is not None and min_charge > max_charge:
        raise ValueError("min_charge cannot exceed max_charge")
    raw_stem = Path(raw_file).stem
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    spectrum_count = 0
    source_spectrum_count = 0
    seen_scans: set[int] = set()
    retained_scans: set[int] = set()
    source_title_count = 0
    source_charge_counts: Counter[int] = Counter()
    retained_charge_counts: Counter[int] = Counter()

    with source.open("r", encoding="utf-8", errors="strict") as reader, temporary.open(
        "w", encoding="ascii", newline="\n"
    ) as writer:
        block: list[str] = []
        in_block = False

        def write_block(lines: list[str]) -> None:
            nonlocal source_spectrum_count, spectrum_count, source_title_count
            scans = [line.split("=", 1)[1] for line in lines if line.startswith("SCANS=")]
            charges = [line.split("=", 1)[1] for line in lines if line.startswith("CHARGE=")]
            titles = [line for line in lines if line.startswith("TITLE=")]
            if len(scans) != 1 or len(charges) != 1:
                raise ValueError("Each MGF block must contain exactly one SCANS and CHARGE field")
            try:
                scan = int(scans[0])
            except ValueError as exc:
                raise ValueError(f"Invalid SCANS value: {scans[0]!r}") from exc
            charge_match = CHARGE_RE.search(charges[0])
            if charge_match is None:
                raise ValueError(f"Invalid CHARGE value for scan {scan}: {charges[0]!r}")
            charge = int(charge_match.group(1))
            if scan in seen_scans:
                raise ValueError(f"Duplicate scan number in {source}: {scan}")
            seen_scans.add(scan)
            source_spectrum_count += 1
            source_charge_counts[charge] += 1
            source_title_count += len(titles)
            if min_charge is not None and charge < min_charge:
                return
            if max_charge is not None and charge > max_charge:
                return
            retained_scans.add(scan)
            retained_charge_counts[charge] += 1
            title = (
                f'TITLE={raw_stem}.{scan}.{scan}.{charge} File:"{raw_file}", '
                f'NativeID:"controllerType=0 controllerNumber=1 scan={scan}"'
            )
            replaced = False
            for line in lines:
                if line.startswith("TITLE="):
                    if not replaced:
                        writer.write(title + "\n")
                        replaced = True
                    continue
                writer.write(line + "\n")
                if line == "BEGIN IONS" and not titles:
                    writer.write(title + "\n")
                    replaced = True
            spectrum_count += 1

        for raw_line in reader:
            line = raw_line.rstrip("\r\n")
            if line == "BEGIN IONS":
                if in_block:
                    raise ValueError("Nested BEGIN IONS")
                block = [line]
                in_block = True
                continue
            if not in_block:
                if line.strip():
                    raise ValueError(f"Unexpected content outside MGF block: {line!r}")
                continue
            block.append(line)
            if line == "END IONS":
                write_block(block)
                block = []
                in_block = False
        if in_block:
            raise ValueError("Unterminated MGF block")

    os.replace(temporary, destination)
    return {
        "raw_file": raw_file,
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "source_sha256": sha256_file(source),
        "destination_sha256": sha256_file(destination),
        "source_spectrum_count": source_spectrum_count,
        "spectrum_count": spectrum_count,
        "source_unique_scan_count": len(seen_scans),
        "unique_scan_count": len(retained_scans),
        "source_title_count": source_title_count,
        "rewritten_title_count": spectrum_count,
        "min_charge": min_charge,
        "max_charge": max_charge,
        "source_charge_counts": dict(sorted(source_charge_counts.items())),
        "retained_charge_counts": dict(sorted(retained_charge_counts.items())),
        "excluded_spectrum_count": source_spectrum_count - spectrum_count,
        "transformation": (
            "filter complete MGF blocks by recorded precursor charge, then rewrite TITLE; "
            "all other lines in retained blocks are preserved"
            if min_charge is not None or max_charge is not None
            else "TITLE field only; all other MGF lines preserved"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-file", required=True)
    parser.add_argument("--min-charge", type=int)
    parser.add_argument("--max-charge", type=int)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    audit = normalize_titles(
        args.input,
        args.output,
        args.raw_file,
        min_charge=args.min_charge,
        max_charge=args.max_charge,
    )
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
