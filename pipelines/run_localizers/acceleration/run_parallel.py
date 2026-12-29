"""Finish independent cells concurrently, preserving completed serial measurements."""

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

import concurrent.futures
import json
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pipelines.run_localizers.acceleration.run_unified_rerun_accelerated as e

BASE = e.BASE
REV = BASE / 'protocol_revisions/accelerated_parallel_v3'


def worker(job):
    slot = (multiprocessing.current_process()._identity[0] - 1) % 10
    cores = list(range(16 + slot * 8, 24 + slot * 8))
    os.sched_setaffinity(0, cores)
    out = BASE / 'runs' / job['dataset'] / job['method'] / 'repeat_1'
    status = REV / (job['dataset'] + '_' + job['method'] + '.json')
    e.js(status, dict(job, status='RUNNING', pid=os.getpid(), cores=cores, utc=e.now()))
    try:
        if (out / 'measurement.json').exists():
            previous = json.loads((out / 'measurement.json').read_text())
            if previous['returncode'] == 0:
                return dict(job, status='ALREADY_COMPLETED')
            archive = REV / 'previous_failed_attempts' / job['dataset'] / job['method']
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out), str(archive))
        receipt = e.measure(job, BASE / 'frozen_inputs' / job['dataset'], out)
        result = dict(job, status='COMPLETED' if receipt['returncode'] == 0 else 'FAILED',
                      wall_seconds=receipt['wall_seconds'], utc=e.now())
    except Exception as exc:
        result = dict(job, status='FAILED', error=repr(exc), utc=e.now())
    e.js(status, result)
    return result


def refresh():
    e.refresh()
    rows = list(
        __import__('csv').DictReader((BASE / 'benchmark_execution_status.csv').open()))
    live = {}
    for path in REV.glob('PXD*.json'):
        record = json.loads(path.read_text())
        if record.get('status') == 'RUNNING':
            live[(record['dataset'], record['method'])] = record
    for row in rows:
        if (row['dataset'], row['method']) in live:
            row['execution_status'] = 'RUNNING'
    e.save(BASE / 'benchmark_execution_status.csv', rows)
    e.js(REV / 'parallel_progress.json', dict(utc=e.now(), running=list(live.values()),
         completed=sum(r['execution_status'] == 'COMPLETED' for r in rows),
         failed=sum(r['execution_status'] == 'FAILED' for r in rows)))


def main():
    active = json.loads((REV / 'active_serial_job.json').read_text())
    jobs = json.loads((BASE / 'job_manifest.json').read_text())
    pending = []
    for job in jobs:
        if (job['dataset'], job['method']) == (active['job']['dataset'], active['job']['method']):
            continue
        receipt = BASE / 'runs' / job['dataset'] / job['method'] / 'repeat_1/measurement.json'
        if receipt.exists() and json.loads(receipt.read_text())['returncode'] == 0:
            continue
        pending.append(job)
    # Start longest independent work first; never share mutable output directories.
    priority = {'DeepFLR': 0, 'DeepMS2-phospho': 1, 'PhosSight': 2, 'DeepRescore2': 3}
    pending.sort(key=lambda j: priority.get(j['method'], 4))
    e.js(REV / 'controller.json', dict(pid=os.getpid(), status='RUNNING', jobs=pending,
         max_parallel=10, threads_per_cell=8, utc=e.now()))
    with concurrent.futures.ProcessPoolExecutor(max_workers=10,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(worker, job): job for job in pending}
        while futures:
            done, _ = concurrent.futures.wait(futures, timeout=20,
                    return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                print(json.dumps(future.result()), flush=True)
                del futures[future]
            refresh()
    # Let the preserved serial measurement finish; its scheduler then stops at the guard.
    while psutil.pid_exists(active['pid']):
        try:
            if psutil.Process(active['pid']).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        refresh()
        time.sleep(20)
    original = REV / 'previous_source_manifest.json'
    (BASE / 'source_manifest.json').write_bytes(original.read_bytes())
    refresh()
    e.js(REV / 'controller.json', dict(pid=os.getpid(), status='QUEUE_FINISHED_CHECK_FAILURES', utc=e.now()))


if __name__ == '__main__':
    main()
