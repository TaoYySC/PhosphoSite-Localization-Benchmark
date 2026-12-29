"""Run only restored/scoring-changed PSMs; preserve every earlier native result."""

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
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/'acceleration'))
import pipelines.run_localizers.acceleration.run_unified_rerun_accelerated as e
BASE=e.ROOT/'results/nine_method_benchmark/input_revision_v2'


def execute(job):
    slot=(multiprocessing.current_process()._identity[0]-1)%10
    os.sched_setaffinity(0,list(range(32+slot*8,40+slot*8)))
    ds=job['dataset'];method=job['method']
    out=BASE/'runs'/ds/method/'run_1'
    state=BASE/'execution_states'/(ds+'_'+method+'.json')
    if (out/'evaluation_status.json').exists():return json.loads((out/'evaluation_status.json').read_text())
    if method=='DeepMS2-phospho':
        pilot=BASE/'pilot_runs/DeepMS2_phospho/completed.json'
        while not pilot.exists():time.sleep(5)
        assert json.loads(pilot.read_text())['processed_psms']==2
    def command(dataset,m,inp,dest):
        target=dest/'native'/m
        if m=='DeepFLR':
            return [os.environ.get("DEEPFLR_PYTHON", "python"),str(HERE.parent/'acceleration/run_finalization_deepflr_parallel.py'),'--input-root',str(inp),'--output-root',str(target)]
        if m=='DeepMS2-phospho':
            return [e.PY,str(HERE/'run_deepms2_explicit_chemistry.py'),'--dataset',dataset,'--input-root',str(inp),'--output-root',str(target)]
        if m=='LuciPHOr2':
            return [e.PY,str(HERE.parent/'repairs/run_luciphor_repair.py'),'--dataset',dataset,'--input-root',str(inp),'--output-root',str(target)]
        methods=['PhosphoRS',m] if m in {'PhosSight','DeepRescore2'} else [m]
        return [e.PY,str(HERE/'run_finalization_native_revised.py'),'--dataset',dataset,'--input-root',str(inp),'--output-root',str(dest/'native'),'--methods',*methods]
    e.command=command
    e.js(state,dict(job,status='RUNNING',pid=os.getpid(),utc=e.now(),cpu_affinity=sorted(os.sched_getaffinity(0))))
    try:
        r=e.measure(job,BASE/'delta_inputs'/ds,out)
        result=dict(job,status='COMPLETED' if r['returncode']==0 else 'FAILED',wall_seconds=r['wall_seconds'],utc=e.now())
    except Exception as exc:
        result=dict(job,status='FAILED',error=repr(exc),utc=e.now())
    e.js(state,result)
    return result


if __name__=='__main__':
    jobs=[]
    order=['DeepFLR','DeepMS2-phospho','PhosSight','DeepRescore2','PhosphoRS','AScorePro','PTMProphet','LuciPHOr2','MaxQuant']
    for method in order:
        for ds in ['PXD000138','PXD031171']:
            jobs.append(dict(dataset=ds,method=method,repeat=1,method_variant='AUTHOR_PDEEP2_ALLMOD_EXPLICIT_CHEMISTRY' if method=='DeepMS2-phospho' else 'FROZEN_PRETRAINED_RELOCALIZATION' if method=='DeepRescore2' else 'CURRENT_NATIVE_CONFIG'))
    e.js(BASE/'execution_controller.json',dict(status='RUNNING',pid=os.getpid(),jobs=jobs,scope='Delta PSMs only; reuse unaffected existing native results'))
    with concurrent.futures.ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(execute,jobs):print(json.dumps(result),flush=True)
    e.js(BASE/'execution_controller.json',dict(status='FINISHED_CHECK_RESULTS',pid=os.getpid(),utc=e.now()))
