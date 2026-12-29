"""Compare discrepant local RAWs with independently downloaded PRIDE copies."""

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
import itertools
import json
import os
import shutil
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from pipelines.prepare_data.pxd023665.preprocess import DATA, OUTPUT, RUNS, read_tsv, save_json


ARCHIVE = "https://ftp.pride.ebi.ac.uk/pride/data/archive/2021/04/PXD023665"
VERIFIED = DATA / "source_verification/raw"


def digests(path):
    md5, sha1, sha256 = hashlib.md5(), hashlib.sha1(), hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            for digest in (md5, sha1, sha256):
                digest.update(block)
    return {"md5": md5.hexdigest(), "sha1": sha1.hexdigest(), "sha256": sha256.hexdigest()}


def download_segment(url, size, left, right, directory, attempts=3):
    """Only exact HTTP ranges with exact byte lengths become resumable chunks."""
    target = directory / f"{left}-{right}.part"
    complete = directory / f"{left}-{right}.json"
    if target.is_file() and complete.is_file():
        record = json.loads(complete.read_text())
        if (record.get("url") == url and record.get("start") == left
                and record.get("end_exclusive") == right and record.get("bytes") == right-left
                and target.stat().st_size == right - left
                and digests(target)["sha256"] == record["sha256"]):
            return target
        raise ValueError(f"saved source range changed: {target}")
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={left}-{right - 1}", "Accept-Encoding": "identity",
                "User-Agent": "PXD023665-source-verification/1.0",
            })
            with urllib.request.urlopen(request, timeout=60) as response:
                expected = f"bytes {left}-{right - 1}/{size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"unsafe source range: {response.status}, {response.headers.get('Content-Range')}")
                count = 0
                with target.open("wb") as handle:
                    while block := response.read(256 * 1024):
                        count += len(block)
                        if count > right - left:
                            raise ValueError("oversized source range")
                        handle.write(block)
                if count != right - left:
                    raise ValueError(f"short source range: {count}/{right-left}")
            save_json(complete, {"url": url, "start": left, "end_exclusive": right,
                                 "bytes": count, "sha256": digests(target)["sha256"]})
            return target
        except (OSError, ValueError) as exc:
            print(f"range retry {Path(url).name} {left}-{right} attempt={attempt + 1}: {exc}", flush=True)
            if attempt + 1 == attempts:
                raise
            time.sleep(min(15, attempt + 1))


def complete_ranges(jobs, workers):
    """Bound submitted work so a failed range cannot launch the whole archive."""
    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(download_segment, *job) for job in itertools.islice(jobs, workers)}
        try:
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                # Check every completed request before scheduling any more work.
                for future in done:
                    future.result()
                for _ in done:
                    yield 1
                    job = next(jobs, None)
                    if job is not None:
                        active.add(pool.submit(download_segment, *job))
        except BaseException:
            for future in active:
                future.cancel()
            raise


def reconcile(workers=4, chunk_bytes=8 * 1024 * 1024):
    if not 1 <= workers <= 8 or chunk_bytes < 1:
        raise ValueError("workers must be 1-8 and chunk size must be positive")
    runs = list(read_tsv(OUTPUT / "reference/run_metadata.tsv"))
    if len(runs) != len(RUNS) or {r["run_id"] for r in runs} != set(RUNS):
        raise ValueError("reconciliation requires all twelve inventoried runs")
    VERIFIED.mkdir(parents=True, exist_ok=True)
    pending = [r for r in runs if r["integrity_pass"].lower() != "true"]
    per_run_jobs = []
    for run in pending:
        directory = VERIFIED / (run["raw_file"] + ".ranges")
        directory.mkdir(exist_ok=True)
        size = int(run["expected_bytes"])
        per_run_jobs.append([(f"{ARCHIVE}/{run['raw_file']}", size, left,
                              min(left + chunk_bytes, size), directory)
                             for left in range(0, size, chunk_bytes)])
    jobs = [job for group in itertools.zip_longest(*per_run_jobs) for job in group if job]
    started = time.monotonic()
    for index, _ in enumerate(complete_ranges(jobs, workers), 1):
        if index % 16 == 0 or index == len(jobs):
            print(json.dumps({"source_ranges_complete": index, "source_ranges_total": len(jobs),
                              "elapsed_seconds": round(time.monotonic()-started)}), flush=True)
    records = []
    for run in runs:
        local = Path(run["raw_path"])
        original = digests(local)
        if original["md5"] != run["md5"] or original["sha1"] != run["sha1"]:
            raise ValueError(f"local RAW changed since inventory: {local}")
        record = {"run_id": run["run_id"], "original_path": str(local),
                  "original_hashes": original, "bytes": local.stat().st_size,
                  "expected_md5": run["expected_md5"],
                  "pride_checksum_untyped": run["pride_checksum_untyped"]}
        if run in pending:
            final = VERIFIED / run["raw_file"]
            if not final.exists():
                assembling = final.with_suffix(".raw.assembling")
                with assembling.open("wb") as writer:
                    for left in range(0, int(run["expected_bytes"]), chunk_bytes):
                        right = min(left + chunk_bytes, int(run["expected_bytes"]))
                        with (VERIFIED / (run["raw_file"] + ".ranges") / f"{left}-{right}.part").open("rb") as reader:
                            shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
                os.replace(assembling, final)
            source = digests(final)
            if final.stat().st_size != int(run["expected_bytes"]):
                raise ValueError(f"incorrect source copy size: {final}")
            record.update({"source_url": f"{ARCHIVE}/{run['raw_file']}",
                           "source_copy_path": str(final), "source_hashes": source,
                           "local_equals_current_source": original == source,
                           "source_matches_reference_md5": source["md5"] == run["expected_md5"],
                           "source_sha1_matches_pride_checksum": source["sha1"] == run["pride_checksum_untyped"]})
            if record["source_matches_reference_md5"] and record["source_sha1_matches_pride_checksum"]:
                record.update({"status": "independent_source_matches_both_references", "selected_path": str(final)})
            elif original == source:
                record.update({"status": "current_source_corroborated_historical_checksums_unresolved",
                               "selected_path": str(local)})
            else:
                record.update({"status": "unresolved_source_and_local_and_reference_disagree", "selected_path": ""})
        else:
            record.update({"status": "local_matches_both_references", "selected_path": str(local)})
        records.append(record)
        print(json.dumps({"run": run["run_id"], "status": record["status"]}), flush=True)
    result = {"dataset": "PXD023665", "original_raws_preserved": True,
              "checksum_algorithm_note": "PRIDE API checksum is untyped; SHA1 is a diagnostic comparison",
              "runs": records, "unresolved_runs": [r["run_id"] for r in records if not r["selected_path"]],
              "historical_checksum_exceptions": [r["run_id"] for r in records if r["status"].startswith("current_source")]}
    save_json(OUTPUT / "qc/raw_reconciliation.json", result)
    if result["unresolved_runs"]:
        raise ValueError("RAW source reconciliation remains unresolved")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    reconcile(args.workers)
