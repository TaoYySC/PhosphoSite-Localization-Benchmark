"""Complete native candidate exports without changing frozen scientific inputs."""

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
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'acceleration'))
import pipelines.run_localizers.acceleration.run_unified_rerun_accelerated as e


def run(dataset):
    slot = (multiprocessing.current_process()._identity[0] - 1) % 2
    os.sched_setaffinity(0, list(range(104 + slot * 4, 108 + slot * 4)))
    job = dict(dataset=dataset, method='LuciPHOr2', repeat=1, method_variant='CURRENT_NATIVE_CONFIG')
    out = e.BASE / 'result_repairs_v3' / dataset / 'LuciPHOr2/run_1'
    if (out / 'evaluation_status.json').exists():
        return json.loads((out / 'evaluation_status.json').read_text())
    e.command = lambda ds, method, inp, dest: [e.PY, str(HERE / 'run_luciphor_repair.py'),
        '--dataset', ds, '--input-root', str(inp), '--output-root', str(dest / 'native' / method)]
    e.js(out / 'repair_status.json', dict(job, status='RUNNING', pid=os.getpid(), utc=e.now()))
    try:
        receipt = e.measure(job, e.BASE / 'frozen_inputs' / dataset, out)
        result = dict(job, status='COMPLETED' if receipt['returncode'] == 0 else 'FAILED', utc=e.now())
    except Exception as exc:
        result = dict(job, status='FAILED', error=repr(exc), utc=e.now())
    e.js(out / 'repair_status.json', result)
    return result


if __name__ == '__main__':
    root = e.BASE / 'result_repairs_v3'
    e.js(root / 'controller.json', dict(pid=os.getpid(), status='RUNNING',
         purpose='Preserve full native permutation scores; admit all finite positive original expectation scores for PXD000759 scoring, without changing modeling threshold'))
    datasets = ['PXD000759', 'PXD014525', 'PXD028601', 'PXD007058', 'PXD008707', 'PXD013210']
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(run, datasets):
            print(json.dumps(result), flush=True)
    e.js(root / 'controller.json', dict(pid=os.getpid(), status='FINISHED_CHECK_RESULTS', utc=e.now()))
