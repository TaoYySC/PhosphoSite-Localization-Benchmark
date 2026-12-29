"""Resume two numeric-run adapter failures, reusing completed dependencies explicitly."""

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

import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/'acceleration'))
import pipelines.run_localizers.acceleration.run_unified_rerun_accelerated as e
BASE=e.ROOT/'results/nine_method_benchmark/input_revision_v2'
os.sched_setaffinity(0,list(range(16,32)))


if __name__=='__main__':
    for method in ['PhosSight','DeepRescore2']:
        job=dict(dataset='PXD000138',method=method,repeat=1,method_variant='FROZEN_PRETRAINED_RELOCALIZATION' if method=='DeepRescore2' else 'CURRENT_NATIVE_CONFIG')
        out=BASE/'baseline_repairs/PXD000138'/method/'run_1'
        if (out/'evaluation_status.json').exists():continue
        native=out/'native';native.mkdir(parents=True,exist_ok=True)
        source=e.BASE/'runs/PXD000138'/method/'repeat_1/native/PhosphoRS'
        assert (source/'completed.json').exists()
        (native/'PhosphoRS').symlink_to(source,target_is_directory=True)
        if method=='DeepRescore2':
            components=BASE/'baseline_repairs/PXD000138/PhosSight/run_1/native/PhosSight/components'
            if (components/'pdeep3_candidate_scores.tsv').exists():
                (native/'PhosSight').mkdir()
                (native/'PhosSight/components').symlink_to(components,target_is_directory=True)
        e.command=lambda ds,m,inp,dest:[e.PY,str(HERE/'run_finalization_native_revised.py'),'--dataset',ds,
            '--input-root',str(inp),'--output-root',str(dest/'native'),'--methods','PhosphoRS',m]
        e.js(out/'repair_status.json',dict(status='RUNNING',pid=os.getpid(),method=method,upstream_phosphors=str(source)))
        try:
            receipt=e.measure(job,e.BASE/'frozen_inputs/PXD000138',out)
            receipt.update(formal_timing_protocol='ORDINARY_DTYPE_REPAIR_WITH_EXPLICIT_DEPENDENCY_REUSE',
                controlled_comparable_timing=False,historical_score_reuse=True,
                reuse_scope='Completed PhosphoRS dependency, and identical current PhosSight components for DeepRescore2 when available; target localization newly executed')
            e.js(out/'measurement.json',receipt)
            e.js(out/'repair_status.json',dict(status='COMPLETED' if receipt['returncode']==0 else 'FAILED',method=method,wall_seconds=receipt['wall_seconds']))
        except Exception as exc:
            e.js(out/'repair_status.json',dict(status='FAILED',method=method,error=repr(exc)))
