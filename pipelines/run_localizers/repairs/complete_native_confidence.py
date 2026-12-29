"""Use recovered observed PEPs in a separate native LuciPHOr2 invocation."""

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
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/'acceleration'))
import pipelines.run_localizers.acceleration.run_unified_rerun_accelerated as e


def run(dataset):
    os.sched_setaffinity(0, list(range(104,112)))
    table=e.BASE/'result_repairs_v3/source_confidence'/(dataset+'.tsv')
    rows=e.read_tsv(table)
    baseline=e.BASE/'runs'/dataset/'LuciPHOr2/repeat_1/native/LuciPHOr2/completed.json'
    old=json.loads(baseline.read_text())['processed_psms']
    out=e.BASE/'result_repairs_v3'/dataset/'LuciPHOr2/confidence_recovery'
    if (out/'measurement.json').exists():return
    old_ids={r['psm_id'] for r in e.read_tsv(baseline.parent/'localization_summary.tsv')}
    added_ids={r['psm_id'] for r in rows}-old_ids
    if not added_ids:
        e.js(out/'repair_status.json',dict(status='NO_COVERAGE_GAIN_FROM_SINGLE_ORIGINAL_PEP_COHORT',
             original_processed=old,recovered_confidence_psms=len(rows),
             reason='Do not mix hyperscores and identification probabilities on one native score scale'))
        return
    job=dict(dataset=dataset,method='LuciPHOr2',repeat=1,method_variant='CURRENT_NATIVE_CONFIG')
    e.command=lambda ds,m,inp,dest: [e.PY,str(HERE/'run_luciphor_repair.py'),'--dataset',ds,
        '--input-root',str(inp),'--output-root',str(dest/'native'/m),'--confidence-table',str(table)]
    e.js(out/'repair_status.json',dict(status='RUNNING',pid=os.getpid(),input_confidence_psms=len(rows)))
    try:
        r=e.measure(job,e.BASE/'frozen_inputs'/dataset,out)
        e.js(out/'repair_status.json',dict(status='COMPLETED' if r['returncode']==0 else 'FAILED',
             wall_seconds=r['wall_seconds'],source_confidence_table=str(table)))
    except Exception as exc:
        e.js(out/'repair_status.json',dict(status='FAILED',error=repr(exc)))


if __name__=='__main__':
    if len(sys.argv)>1:
        run(sys.argv[1]);raise SystemExit(0)
    summary=e.BASE/'result_repairs_v3/source_confidence/recovery_summary.json'
    while not summary.exists():time.sleep(5)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,['PXD007058','PXD008707']))
