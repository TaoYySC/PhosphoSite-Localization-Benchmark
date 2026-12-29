#!/usr/bin/env python3
"""Convert verified U2OS RAWs; only exit-zero outputs get completion markers."""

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
from pathlib import Path

from pipelines.prepare_data.pxd023665.preprocess import OUTPUT, ROOT, require_conversion_sources, validate_conversion


def convert(run):
    raw = Path(run["raw_path"])
    if not run.get("source_verification_status") or raw.stat().st_size != int(run["expected_bytes"]):
        raise ValueError(f"unverified RAW: {raw}")
    digest = hashlib.md5()
    with raw.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != run["md5"]:
        raise ValueError(f"RAW changed after inventory: {raw}")
    run_id = run["run_id"]
    output = OUTPUT / "spectra" / run_id
    output.mkdir(parents=True, exist_ok=True)
    parser = ROOT / "tools/ThermoRawFileParser/v1.4.5"
    base = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{ROOT}:/work", "-v", f"{parser}:/app:ro", "-w", "/app",
            "mono:6.12.0.182", "mono", "ThermoRawFileParser.exe",
            "-i", "/work/" + str(raw.relative_to(ROOT))]
    products = [("mgf", "0", ["-L", "2", "-P", "-m", "1", "-c",
                 "/work/" + str((output / f"{run_id}-metadata.txt").relative_to(ROOT))]),
                ("indexed.mzML", "2", ["-m", "2"])]
    for suffix, fmt, extra in products:
        target = output / f"{run_id}.{suffix}"
        marker = output / f"{suffix}.complete.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if (saved["raw_md5"] == run["md5"] and target.is_file()
                    and target.stat().st_size == saved["bytes"]
                    and saved.get("exit_code") == 0 and saved.get("validation")):
                continue
            raise ValueError(f"changed conversion product: {target}")
        command = base + ["-b", "/work/" + str(target.relative_to(ROOT)), "-f", fmt] + extra
        print(f"converting {run_id} {suffix}", flush=True)
        with (output / f"{suffix}.conversion.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not target.is_file() or not target.stat().st_size:
            raise ValueError(f"empty conversion: {target}")
        validation = validate_conversion(target, suffix, run["raw_file"])
        marker.write_text(json.dumps({"raw_md5": run["md5"], "bytes": target.stat().st_size,
                                      "validation": validation, "exit_code": 0, "command": command}, indent=2) + "\n")
    print(f"converted {run_id}", flush=True)
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows = require_conversion_sources()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = list(pool.map(convert, rows))
    print(json.dumps({"converted_runs": completed}))
