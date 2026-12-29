"""Fill missing LuciPHOr2 predictions from separately modeled original-confidence cohorts.

import os
Raw search score scales are never mixed in a LuciPHOr2 model. Each cohort is
executed natively with its actual confidence scale. Selection prefers the
existing complete native output and only fills missing physical PSMs; truth
and localization correctness never influence selection.
"""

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
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest
BASE=ROOT/'results/nine_method_benchmark/unified_rerun_v1'
PY=os.environ.get("PHOSLOC_PYTHON", "python")


def merge(ds):
    root=BASE/'result_repairs_v3'/ds/'LuciPHOr2'
    original=root/'run_1/native/LuciPHOr2'
    extra=root/'confidence_recovery/native/LuciPHOr2'
    while not (original/'evaluation/completed.json').exists() or not (extra/'evaluation/completed.json').exists():
        if (root/'confidence_recovery/repair_status.json').exists():
            status=json.loads((root/'confidence_recovery/repair_status.json').read_text())
            if status.get('status') in {'FAILED','NO_COVERAGE_GAIN_FROM_SINGLE_ORIGINAL_PEP_COHORT'}:
                return dict(dataset=ds,status='SOURCE_COHORT_NOT_AVAILABLE',details=status)
        time.sleep(10)
    destination=root/'merged_confidence_cohorts'
    if (destination/'evaluation/completed.json').exists():return
    selected={};candidates=defaultdict(list);origins=[]
    for source,label in [(original,'PRIMARY_NATIVE_SEARCH_SCORE_COHORT'),(extra,'ORIGINAL_MAXQUANT_PEP_COHORT')]:
        scores=defaultdict(list)
        for row in read_tsv(source/'candidate_scores.tsv'):scores[row['spectrum_id']].append(row)
        for row in read_tsv(source/'localization_summary.tsv'):
            sid=row['spectrum_id']
            if sid in selected:continue
            selected[sid]=dict(row,native_confidence_cohort=label,native_prediction_source=str(source))
            candidates[sid]=[dict(c,native_confidence_cohort=label,native_prediction_source=str(source)) for c in scores[sid]]
            origins.append(dict(psm_id=row['psm_id'],spectrum_id=sid,source=str(source),native_confidence_cohort=label,
                selection_rule='Existing primary output first; supplemental native output only for missing physical PSMs',truth_used_for_selection=False))
    save(destination/'localization_summary.tsv',list(selected.values()))
    save(destination/'candidate_scores.tsv',[r for group in candidates.values() for r in group])
    save(destination/'native_prediction_provenance.tsv',origins)
    inp=BASE/'frozen_inputs'/ds
    js(destination/'completed.json',dict(dataset=ds,processed_psms=len(selected),input_sha256=digest(inp/'benchmark_psm.tsv'),
        variant='LUCIPHOR2_SEPARATE_NATIVE_CONFIDENCE_COHORTS',raw_confidence_scales_mixed=False,
        original_modeling_thresholds_preserved=True,truth_used_for_prediction_or_selection=False,
        native_formula_or_weights_changed=False,source_invocations=[str(original),str(extra)],
        interpretation='Native identification-confidence cohorts modeled separately; empirical evaluation uses recorded native delta scores. No uniform prospective FDR is claimed.'))
    with (destination/'evaluation.log').open('w') as f:
        subprocess.run([PY,str(HERE.parent/'evaluate_native_execution.py'),'--dataset',ds,'--method','LuciPHOr2',
            '--input-root',str(inp),'--output-root',str(destination)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    return dict(dataset=ds,status='MERGED_EVALUATED',processed_psms=len(selected),original_psms=len(read_tsv(original/'localization_summary.tsv')))


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(merge,['PXD007058','PXD008707']):print(json.dumps(result),flush=True)
