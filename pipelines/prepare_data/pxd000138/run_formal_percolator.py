#!/usr/bin/env python3
"""Run global and 96 per-run Percolator models for formal Primary search."""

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

from pipelines.prepare_data.pxd000138.run_pilot_percolator import combine_pin, run_percolator


def run_number(path: Path) -> int:
    return int(path.name.split(".", 1)[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    unified = root / "results/PXD000138/formal/unified_search"
    formal = unified / "formal/primary"
    pins = sorted((formal / "runs").glob("*.primary.pin"), key=run_number)
    if len(pins) != 96:
        raise ValueError(f"Expected 96 formal PIN files, found {len(pins)}")

    percolator = formal / "percolator"
    percolator.mkdir(parents=True, exist_ok=True)
    combined = percolator / "formal_primary.combined.pin"
    combined_rows = combine_pin(pins, combined)
    summary_rows = []

    result = run_percolator(unified, combined, percolator / "global")
    result.update({"scope": "global", "raw_file": "all"})
    summary_rows.append(result)
    if result["return_code"] != 0:
        raise RuntimeError(f"Global Percolator failed; inspect {result['log']}")
    if result["input_rows"] != combined_rows:
        raise ValueError("Global combined PIN row count changed unexpectedly")

    for index, pin in enumerate(pins, 1):
        raw_file = f"{run_number(pin)}.raw"
        result = run_percolator(
            unified,
            pin,
            percolator / "per_run" / Path(raw_file).stem,
        )
        result.update({"scope": "per_run", "raw_file": raw_file})
        summary_rows.append(result)
        if result["return_code"] != 0:
            raise RuntimeError(f"Per-run Percolator failed for {raw_file}; inspect {result['log']}")
        if index % 12 == 0:
            print(f"per_run_completed={index}/96")

    fields = [
        "scope",
        "raw_file",
        "input_pin",
        "input_rows",
        "return_code",
        "target_rows",
        "decoy_rows",
        "log",
    ]
    summary_path = unified / "qc/formal_percolator_runs.tsv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(
        f"formal_percolator=PASS runs={len(summary_rows)} "
        f"input_rows={combined_rows} summary={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
