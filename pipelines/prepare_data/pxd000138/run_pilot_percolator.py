#!/usr/bin/env python3
"""Run global and per-run Percolator PSM-level TDC for the S4 Pilot."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


IMAGE = (
    "quay.io/biocontainers/fragpipe:24.0--hdfd78af_0@"
    "sha256:075b72f0aa577f5b5939b4890b897c6e72626e98ed1b5e7a79a6b3f8cb7f790e"
)
PERCOLATOR = "/usr/local/share/fragpipe-24.0-0/tools/percolator_3_7_1/linux/percolator"


def combine_pin(paths: list[Path], output: Path) -> int:
    header: str | None = None
    rows = 0
    with output.open("w", newline="") as writer:
        for path in paths:
            with path.open() as reader:
                current_header = reader.readline()
                if header is None:
                    header = current_header
                    writer.write(header)
                elif current_header != header:
                    raise ValueError(f"PIN header mismatch: {path}")
                for line in reader:
                    writer.write(line)
                    rows += 1
    return rows


def count_data_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def run_percolator(unified: Path, pin_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    relative_pin = pin_path.relative_to(unified)
    relative_output = output_dir.relative_to(unified)
    command = [
        "docker",
        "run",
        "--rm",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{unified}:/work",
        IMAGE,
        PERCOLATOR,
        "--only-psms",
        "--post-processing-tdc",
        "--search-input",
        "concatenated",
        "--seed",
        "1",
        "--no-analytics",
        "--results-psms",
        f"/work/{relative_output}/target.psms.tsv",
        "--decoy-results-psms",
        f"/work/{relative_output}/decoy.psms.tsv",
        "--xmloutput",
        f"/work/{relative_output}/pout.xml",
        "--decoy-xml-output",
        "--weights",
        f"/work/{relative_output}/weights.tsv",
        f"/work/{relative_pin}",
    ]
    log_path = output_dir / "percolator.log"
    with log_path.open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    return {
        "input_pin": str(pin_path),
        "input_rows": count_data_rows(pin_path),
        "return_code": completed.returncode,
        "target_rows": count_data_rows(output_dir / "target.psms.tsv"),
        "decoy_rows": count_data_rows(output_dir / "decoy.psms.tsv"),
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    unified = root / "results/PXD000138/formal/unified_search"
    summary_rows: list[dict[str, object]] = []

    for workflow in ("primary", "sensitivity"):
        pilot_dir = unified / "pilot" / workflow
        pins = sorted(pilot_dir.glob(f"*.{workflow}.pin"))
        if len(pins) != 5:
            raise ValueError(f"Expected five {workflow} PIN files, found {len(pins)}")
        percolator_dir = pilot_dir / "percolator"
        percolator_dir.mkdir(parents=True, exist_ok=True)
        combined = percolator_dir / f"pilot_{workflow}.combined.pin"
        combined_rows = combine_pin(pins, combined)
        result = run_percolator(unified, combined, percolator_dir / "global")
        result.update({"workflow": workflow, "scope": "global", "raw_file": "all"})
        if result["input_rows"] != combined_rows:
            raise ValueError("Combined PIN row count changed unexpectedly")
        summary_rows.append(result)

        for pin in pins:
            raw_file = pin.name.split(".", 1)[0] + ".raw"
            result = run_percolator(
                unified,
                pin,
                percolator_dir / "per_run" / Path(raw_file).stem,
            )
            result.update({"workflow": workflow, "scope": "per_run", "raw_file": raw_file})
            summary_rows.append(result)

    fields = [
        "workflow",
        "scope",
        "raw_file",
        "input_pin",
        "input_rows",
        "return_code",
        "target_rows",
        "decoy_rows",
        "log",
    ]
    summary_path = unified / "qc/pilot_percolator_runs.tsv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    failures = [row for row in summary_rows if row["return_code"] != 0]
    if failures:
        print(f"Percolator failures: {len(failures)}; inspect {summary_path}")
        return 1
    print(f"Percolator PASS: {len(summary_rows)} runs; summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
