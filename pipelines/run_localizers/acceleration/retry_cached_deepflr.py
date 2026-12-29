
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

import sys,time,json,os,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import pipelines.run_localizers.acceleration.run_unified_rerun_accelerated as e
b=e.BASE;rev=b/'protocol_revisions/accelerated_parallel_v3'
job=dict(dataset='PXD000138',method='DeepFLR',repeat=1,method_variant='CURRENT_NATIVE_CONFIG')
out=b/'runs/PXD000138/DeepFLR/repeat_1';status=rev/'PXD000138_DeepFLR.json'
while not (out/'measurement.json').exists():time.sleep(2)
r=json.loads((out/'measurement.json').read_text())
if r['returncode']==0:raise SystemExit('Previous attempt already completed; no rerun')
archive=rev/'previous_failed_attempts/PXD000138/DeepFLR_pre_cache_optimization'
archive.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(out),str(archive))
os.sched_setaffinity(0,list(range(96,104)))
e.js(status,dict(job,status='RUNNING',pid=os.getpid(),cores=list(range(96,104)),utc=e.now(),optimization='exact_model_input_cache'))
result=e.measure(job,b/'frozen_inputs/PXD000138',out)
e.js(status,dict(job,status='COMPLETED' if result['returncode']==0 else 'FAILED',wall_seconds=result['wall_seconds'],utc=e.now()))
