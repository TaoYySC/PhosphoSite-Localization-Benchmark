#!/usr/bin/env python3
import argparse
import csv
import platform
import subprocess
from pathlib import Path

from .common import sha256_file


def active_download_names():
    output = subprocess.check_output(["ps", "-eo", "cmd"], text=True, errors="replace")
    names = set()
    for line in output.splitlines():
        if "wget" in line and "PXD000138/" in line:
            names.add(line.rsplit("/", 1)[-1].strip())
    return names


def write_inventory(data_dir, manifest_path, output_path):
    active = active_download_names()
    rows = []
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            local = Path(data_dir) / row["fileName"]
            expected = int(row["fileSizeBytes"])
            actual = local.stat().st_size if local.exists() else None
            is_active = row["fileName"] in active
            if not local.exists():
                status = "missing"
            elif is_active:
                status = "downloading"
            elif actual == expected:
                status = "complete_size_match"
            else:
                status = "size_mismatch"
            rows.append(
                {
                    **row,
                    "localPath": str(local.resolve()) if local.exists() else str(local),
                    "localSizeBytes": "" if actual is None else actual,
                    "activeDownload": str(is_active).lower(),
                    "status": status,
                }
            )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Inventory local PXD000138 files")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = write_inventory(args.data_dir, args.manifest, args.output)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
