#!/usr/bin/env python3
"""Create resumable, uncompressed 64-bit mzML inputs dedicated to AScorePro."""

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
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pipelines.prepare_data.pxd023665.preprocess import ROOT, require_conversion_sources
from pipelines.prepare_data.pxd023665.validate_ascore_mzml import validate


DEFAULT_PACKAGE = ROOT / "results/PXD023665/benchmark_inputs/published_maxquant_candidates"
DEFAULT_OUTPUT = ROOT / "results/PXD023665/ascorepro_spectra"
PARSER_DIR = ROOT / "tools/ThermoRawFileParser/v1.4.5"
IMAGE = "mono:6.12.0.182"


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def marker_is_current(marker: Path, target: Path, run: dict[str, str]) -> bool:
    if not marker.is_file() or not target.is_file():
        return False
    try:
        saved = json.loads(marker.read_text())
        validation = saved["validation"]
        return (
            saved.get("status") == "complete"
            and saved.get("raw_md5") == run["md5"]
            and saved.get("bytes") == target.stat().st_size
            and saved.get("exit_code") == 0
            and validation.get("compression") == "none"
            and validation.get("binary_encoding") == "64-bit float"
            and validation.get("required_scans_missing") == 0
            and validation.get("reference_native_scan_ids_match") is True
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def convert_one(run: dict[str, str], package: Path, output: Path, dry_run: bool) -> str:
    run_id = run["run_id"]
    raw = Path(run["raw_path"])
    peptides = package / "native/ascorepro" / run_id / "peptides.tsv"
    reference_mzml = (
        ROOT / "results/PXD023665/preprocessing/spectra" / run_id / f"{run_id}.indexed.mzML"
    )
    run_dir = output / run_id
    target = run_dir / f"{run_id}.ascorepro.mzML"
    partial = run_dir / f"{run_id}.ascorepro.partial.mzML"
    marker = run_dir / "ascorepro.mzML.complete.json"
    conversion_log = run_dir / "conversion.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    if marker_is_current(marker, target, run):
        print(f"Skipping completed AScorePro mzML: {run_id}", flush=True)
        return run_id
    if not raw.is_file() or raw.stat().st_size != int(run["expected_bytes"]):
        raise ValueError(f"missing or wrong-sized verified RAW: {raw}")
    if not peptides.is_file() or not peptides.stat().st_size:
        raise ValueError(f"missing AScorePro peptide table: {peptides}")
    if not reference_mzml.is_file() or not reference_mzml.stat().st_size:
        raise ValueError(f"missing original indexed mzML: {reference_mzml}")

    raw_in_container = "/work/" + str(raw.resolve().relative_to(ROOT.resolve()))
    partial_in_container = "/work/" + str(partial.resolve().relative_to(ROOT.resolve()))
    command = [
        "docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{ROOT}:/work", "-v", f"{PARSER_DIR}:/app:ro", "-w", "/app",
        IMAGE, "mono", "ThermoRawFileParser.exe",
        "-i", raw_in_container, "-b", partial_in_container,
        "-f", "1", "-z", "-l", "2",
    ]
    if dry_run:
        print("DRY-RUN " + " ".join(command), flush=True)
        return run_id

    actual_md5 = file_md5(raw)
    if actual_md5 != run["md5"]:
        raise ValueError(f"verified RAW changed before AScorePro conversion: {raw}")
    partial.unlink(missing_ok=True)
    print(f"Converting AScorePro mzML: {run_id}", flush=True)
    with conversion_log.open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not partial.is_file() or not partial.stat().st_size:
        raise ValueError(f"ThermoRawFileParser produced no AScorePro mzML: {partial}")
    validation = validate(partial, peptides, reference_mzml)
    os.replace(partial, target)
    record = {
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "raw_path": str(raw.resolve()),
        "raw_md5": actual_md5,
        "target": str(target.resolve()),
        "bytes": target.stat().st_size,
        "exit_code": 0,
        "converter": "ThermoRawFileParser v1.4.5",
        "command": command,
        "validation": dict(validation, mzml=str(target.resolve())),
    }
    marker.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Completed AScorePro mzML: {run_id}", flush=True)
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    runs = require_conversion_sources()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = list(
            pool.map(lambda run: convert_one(run, args.package, args.output_dir, args.dry_run), runs)
        )
    print(json.dumps({"runs": completed, "count": len(completed), "dry_run": args.dry_run}))


if __name__ == "__main__":
    main()
