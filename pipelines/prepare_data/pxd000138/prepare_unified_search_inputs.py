#!/usr/bin/env python3
"""Prepare a frozen MGF manifest, sanitizing only documented corrupt peak rows."""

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
from phosloc.paths import DATA

import argparse
import csv
import hashlib
import math
import os

EXPECTED_AFFECTED = {("1.raw", 12726): 25, ("37.raw", 5576): 25}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def invalid_peak(line: str) -> bool:
    fields = line.split()
    if len(fields) < 2:
        return False
    try:
        mz = float(fields[0])
        intensity = float(fields[1])
    except ValueError:
        return True
    return (
        not math.isfinite(mz)
        or mz < 1
        or mz > 5000
        or not math.isfinite(intensity)
        or intensity < 0
        or intensity > 1e12
    )


def sanitize(source: Path, destination: Path, raw_file: str) -> list[dict[str, object]]:
    removed: list[dict[str, object]] = []
    scan: int | None = None
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with source.open(errors="replace") as reader, temporary.open("w") as writer:
        for line_number, line in enumerate(reader, 1):
            stripped = line.strip()
            if stripped.startswith("SCANS="):
                scan = int(stripped.split("=", 1)[1])
            if stripped == "END IONS":
                writer.write(line)
                scan = None
                continue
            if scan is not None and "=" not in stripped and stripped and invalid_peak(stripped):
                fields = stripped.split()
                removed.append(
                    {
                        "raw_file": raw_file,
                        "scan_number": scan,
                        "line_number": line_number,
                        "mz": fields[0] if fields else "",
                        "intensity": fields[1] if len(fields) > 1 else "",
                        "action": "removed_from_search_copy",
                    }
                )
                continue
            writer.write(line)
    os.replace(temporary, destination)
    return removed


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DATA)
    args = parser.parse_args()
    root = args.root.resolve()
    formal = root / "results/PXD000138/formal"
    unified = formal / "unified_search"
    manifest_rows: list[dict[str, object]] = []
    removed_rows: list[dict[str, object]] = []

    for run in range(1, 97):
        raw_file = f"{run}.raw"
        source = formal / "spectra" / str(run) / f"{run}.mgf"
        if not source.is_file():
            raise FileNotFoundError(f"missing converted MGF: {source}")
        affected_scans = [scan for (raw, scan), _ in EXPECTED_AFFECTED.items() if raw == raw_file]
        if affected_scans:
            search_input = unified / "inputs" / str(run) / f"{run}.sanitized.mgf"
            run_removed = sanitize(source, search_input, raw_file)
            removed_rows.extend(run_removed)
            mode = "sanitized_copy"
        else:
            search_input = source
            mode = "original_read_only"
        manifest_rows.append(
            {
                "raw_file": raw_file,
                "source_mgf": str(source),
                "search_input_mgf": str(search_input),
                "input_mode": mode,
                "source_sha256": sha256_file(source),
                "search_input_sha256": sha256_file(search_input),
                "removed_peak_rows": sum(row["raw_file"] == raw_file for row in removed_rows),
            }
        )

    actual = {}
    for row in removed_rows:
        key = (str(row["raw_file"]), int(row["scan_number"]))
        actual[key] = actual.get(key, 0) + 1
    if actual != EXPECTED_AFFECTED:
        raise RuntimeError(f"Unexpected sanitization set: expected {EXPECTED_AFFECTED}, got {actual}")

    write_tsv(
        unified / "config/search_input_manifest.tsv",
        manifest_rows,
        [
            "raw_file",
            "source_mgf",
            "search_input_mgf",
            "input_mode",
            "source_sha256",
            "search_input_sha256",
            "removed_peak_rows",
        ],
    )
    write_tsv(
        unified / "reports/spectrum_sanitization_audit.tsv",
        removed_rows,
        ["raw_file", "scan_number", "line_number", "mz", "intensity", "action"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
