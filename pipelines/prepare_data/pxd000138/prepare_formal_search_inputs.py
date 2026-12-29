#!/usr/bin/env python3
"""Prepare all 96 charge-2/3 MGF copies for the formal Primary search."""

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
import json
from pathlib import Path

from pipelines.prepare_data.pxd000138.normalize_mgf_titles import normalize_titles


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    unified = root / "results/PXD000138/formal/unified_search"
    run_dir = unified / "formal/primary/runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    with (unified / "config/search_input_manifest.tsv").open(newline="") as handle:
        source_rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(source_rows) != 96:
        raise ValueError(f"Expected 96 search inputs, found {len(source_rows)}")

    rows = []
    for source_row in source_rows:
        raw_file = source_row["raw_file"]
        output = run_dir / f"{Path(raw_file).stem}.primary.mgf"
        audit = normalize_titles(
            Path(source_row["search_input_mgf"]),
            output,
            raw_file,
            min_charge=2,
            max_charge=3,
        )
        audit["input_mode"] = source_row["input_mode"]
        rows.append(audit)

    fields = [
        "raw_file",
        "input_mode",
        "source",
        "destination",
        "source_sha256",
        "destination_sha256",
        "source_spectrum_count",
        "spectrum_count",
        "excluded_spectrum_count",
        "source_charge_counts",
        "retained_charge_counts",
    ]
    manifest = unified / "config/formal_primary_input_manifest.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = {field: row.get(field, "") for field in fields}
            for field in ("source_charge_counts", "retained_charge_counts"):
                output[field] = json.dumps(row[field], sort_keys=True, separators=(",", ":"))
            writer.writerow(output)

    total_source = sum(int(row["source_spectrum_count"]) for row in rows)
    total_retained = sum(int(row["spectrum_count"]) for row in rows)
    total_excluded = sum(int(row["excluded_spectrum_count"]) for row in rows)
    if total_source != 1_011_684:
        raise ValueError(f"Unexpected source spectrum total: {total_source}")
    if total_retained != 810_084:
        raise ValueError(f"Unexpected charge-2/3 spectrum total: {total_retained}")
    print(
        f"formal_inputs=96 source={total_source} retained={total_retained} "
        f"excluded={total_excluded} manifest={manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
