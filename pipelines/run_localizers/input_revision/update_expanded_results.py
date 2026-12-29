"""Merge unchanged native results and restored-input executions by physical PSM ID."""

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
import csv
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import time

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT,DATASETS,METHODS,read_tsv,save,js,digest

BASE=ROOT/'results/nine_method_benchmark/input_revision_v2'
OLD=ROOT/'results/nine_method_benchmark/unified_rerun_v1'
spec=importlib.util.spec_from_file_location('current_view_builder',HERE.parent/'repairs/update_current_view.py')
view=importlib.util.module_from_spec(spec);spec.loader.exec_module(view)
old_runtime=view.runtime
view.BASE=BASE;view.OUT=BASE/'current_view_v2'


def choose(ds,method,input_hash):
    root=BASE/'assembled_results'/ds/method
    if not (root/'completed.json').exists():return None
    receipt=json.loads((root/'completed.json').read_text())
    if not receipt['available_native_sources']:return None
    rows=pd.read_parquet(root/'evaluation/psm_results.parquet').to_dict('records')
    return root,rows,(sum(bool(r['method_evaluable']) for r in rows),sum(bool(r['candidate_set_verified']) for r in rows))


def runtime(path,ds,method):
    record=json.loads((path/'component_runs.json').read_text())
    if len(record['native_sources'])==1:
        result=old_runtime(Path(record['native_sources'][0]),ds,method)
        result['source']=str(path)
        return result
    return dict(dataset=ds,method=method,source=str(path),wall_seconds=None,
        protocol='COMPOSITE_NATIVE_RUNS_SEE_COMPONENT_RECEIPTS',controlled_comparable_timing=False,
        component_sources=json.dumps(record['native_sources']),
        reason='Existing cohort and restored PSMs executed separately; no fabricated single-run wall time')


view.choose=choose;view.runtime=runtime


def pending_row(ds,method,psm,truth):
    supported=not(method=='DeepMS2-phospho' and int(psm['charge']) not in {2,3})
    return dict(dataset=ds,method=method,psm_id=psm['psm_id'],spectrum_id=psm['spectrum_id'],
        peptide_sequence=psm['peptide_sequence'],charge=int(psm['charge']),n_phospho=int(psm['n_phospho']),
        predicted_sites='',truth_sites=truth['true_phospho_sites'],truth_verified=True,
        top_isoform_sets='',tie_count=0,prediction_valid=False,method_evaluable=False,
        method_supported=supported,prediction_state='pending_native_execution' if supported else 'unsupported',
        is_correct=None,expected_correct_credit=None,truth_in_top_set=None,confidence=None,common_evaluable=False,
        candidate_count_observed=0,candidate_count_expected=int(psm['candidate_count']),
        candidate_set_verified=False,tie_set_complete=False,
        exclusion_reason='RESTORED_INPUT_AWAITING_NATIVE_EXECUTION' if supported else 'NATIVE_MATCHER_CHARGE_2_3_ONLY',
        native_prediction_source='',native_method_variant='',input_revision='input_revision_v2')


def update():
    with (OLD/'current_view_v3/selected_results.csv').open() as handle:
        previous={(r['dataset'],r['method']):r for r in csv.DictReader(handle)}
    changed={r['psm_id'] for r in read_tsv(BASE/'restoration_audit.tsv') if r['scoring_input_changed']=='True'}
    progress=[];lineage=[]
    for ds in DATASETS:
        inputs=read_tsv(BASE/'full_inputs'/ds/'benchmark_psm.tsv')
        truths={r['psm_id']:r for r in read_tsv(BASE/'full_inputs'/ds/'verified_truth.tsv')}
        for method in METHODS:
            byid={};sources=[];variants=[]
            prior=previous.get((ds,method))
            candidates=[]
            if prior:candidates.append((Path(prior['source']),prior['method_variant'],'UNCHANGED_EXISTING_INPUT'))
            repaired=BASE/'baseline_repairs'/ds/method/'run_1/native'/method
            candidates.append((repaired,'FROZEN_PRETRAINED_RELOCALIZATION' if method=='DeepRescore2' else 'CURRENT_NATIVE_CONFIG','BASELINE_DTYPE_REPAIR'))
            delta=BASE/'runs'/ds/method/'run_1/native'/method
            candidates.append((delta,'AUTHOR_PDEEP2_ALLMOD_EXPLICIT_CHEMISTRY' if method=='DeepMS2-phospho' else 'FROZEN_PRETRAINED_RELOCALIZATION' if method=='DeepRescore2' else 'CURRENT_NATIVE_CONFIG','RESTORED_INPUT_NATIVE_EXECUTION'))
            repaired=BASE/'targeted_repairs_v3'/ds/method
            candidates.append((repaired,'AUTHOR_PDEEP2_ALLMOD_ACTUAL_CHARGE_4_5' if method=='DeepMS2-phospho' else 'FROZEN_PRETRAINED_RELOCALIZATION' if method=='DeepRescore2' else 'CURRENT_NATIVE_CONFIG','TARGETED_ADAPTER_REPAIR'))
            for native,variant,scope in candidates:
                path=native/'evaluation/psm_results.parquet'
                if not (native/'evaluation/completed.json').exists():continue
                records=pd.read_parquet(path).to_dict('records')
                sources.append(str(native));variants.append(variant)
                for row in records:
                    pid=row['psm_id']
                    if pid not in truths:raise ValueError('Source PSM outside full historical input: '+pid)
                    if scope in {'UNCHANGED_EXISTING_INPUT','BASELINE_DTYPE_REPAIR'} and pid in changed:continue
                    assert str(row['truth_sites'])==truths[pid]['true_phospho_sites']
                    row.update(native_prediction_source=str(native),native_method_variant=variant,
                        native_execution_scope=scope,input_revision='input_revision_v2')
                    byid[pid]=row
            rows=[]
            for psm in inputs:
                row=byid.get(psm['psm_id']) or pending_row(ds,method,psm,truths[psm['psm_id']])
                assert row['spectrum_id']==psm['spectrum_id'] and row['peptide_sequence']==psm['peptide_sequence'] and int(row['charge'])==int(psm['charge'])
                rows.append(row)
            output=BASE/'assembled_results'/ds/method
            save(output/'evaluation/psm_results.parquet',rows)
            save(output/'localization_summary.tsv',[{k:r.get(k) for k in ['psm_id','spectrum_id','predicted_sites','top_isoform_sets','tie_count','prediction_state','native_prediction_source','native_method_variant']} for r in rows if r['top_isoform_sets']])
            js(output/'completed.json',dict(input_sha256=digest(BASE/'full_inputs'/ds/'benchmark_psm.tsv'),
                full_input_psms=len(rows),available_native_sources=len(sources),method_variants=sorted(set(variants)),
                native_scores_recomputed_during_merge=False,truth_used_for_prediction_selection=False))
            js(output/'component_runs.json',dict(native_sources=sources,method_variants=sorted(set(variants)),
                per_psm_source='native_prediction_source in evaluation/psm_results.parquet'))
            progress.append(dict(dataset=ds,method=method,input_psms=len(rows),
                prediction_psms=sum(bool(r['top_isoform_sets']) for r in rows),
                evaluable_psms=sum(bool(r['method_evaluable']) for r in rows),
                pending_native_psms=sum(r['prediction_state']=='pending_native_execution' for r in rows),
                unsupported_psms=sum(r['prediction_state']=='unsupported' for r in rows),
                native_sources=len(sources),method_variants='|'.join(sorted(set(variants)))))
            lineage.extend(dict(dataset=ds,method=method,source=s) for s in sources)
    view.update()
    for row in progress:
        pending=row['pending_native_psms']
        state_path=BASE/'execution_states'/(row['dataset']+'_'+row['method']+'.json')
        state=json.loads(state_path.read_text()).get('status') if state_path.exists() else None
        repair_path=BASE/'baseline_repairs'/row['dataset']/row['method']/'run_1/repair_status.json'
        repair=json.loads(repair_path.read_text()).get('status') if repair_path.exists() else None
        if pending:
            row['execution_status']='FAILED' if 'FAILED' in {state,repair} else 'RUNNING' if 'RUNNING' in {state,repair} else 'READY_TO_RUN'
        else:
            row['execution_status']='PARTIAL_SUPPORTED_INPUT' if row['unsupported_psms'] else 'COMPLETED' if row['dataset'] in {'PXD000138','PXD031171'} else 'REUSED_VERIFIED'
    save(BASE/'current_view_v2/restored_execution_progress.csv',progress)
    save(BASE/'current_view_v2/native_source_lineage.csv',lineage)
    # These declarations describe actual per-PSM predictor configurations.
    for filename in ['selected_results.csv','benchmark_metrics.csv','benchmark_execution_status.csv']:
        path=BASE/'current_view_v2'/filename
        frame=pd.read_csv(path,keep_default_na=False)
        if filename=='benchmark_execution_status.csv':
            frame=frame.merge(pd.DataFrame(progress)[['dataset','method','execution_status','input_psms','pending_native_psms','prediction_psms','unsupported_psms']],on=['dataset','method'],how='left',validate='one_to_one')
        if 'method_variant' in frame:
            for r in progress:
                if r['dataset'] in {'PXD000138','PXD031171'} and r['method']=='DeepMS2-phospho' and 'AUTHOR_PDEEP2' in r['method_variants']:
                    mask=(frame.dataset==r['dataset'])&(frame.method==r['method'])
                    frame.loc[mask,'method_variant']='PER_PSM_NATIVE_DEEPDIA_OR_EXPLICIT_PDEEP2_CHEMISTRY'
        frame.to_csv(path,index=False)
    js(BASE/'current_view_v2/input_revision_summary.json',dict(total_psms=sum(len(read_tsv(BASE/'full_inputs'/ds/'benchmark_psm.tsv')) for ds in DATASETS),
        historical_psms_retained=True,global_fixed_C_exclusion_removed=True,
        precursor_fields_from_original_sources=True,precursor_differences_preserved_as_diagnostics=True,
        pending_native_psms=sum(r['pending_native_psms'] for r in progress),
        sources=lineage,historical_freezes_overwritten=False))
    print('Expanded full-input tables assembled; pending native PSM-method pairs:',sum(r['pending_native_psms'] for r in progress),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    link=BASE/'frozen_inputs'
    if not link.exists():link.symlink_to(BASE/'full_inputs',target_is_directory=True)
    while True:
        with (BASE/'.expanded_results.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            watched=[OLD/'current_view_v3/selected_results.csv']
            watched+=list((BASE/'runs').glob('*/*/run_1/native/*/evaluation/completed.json'))
            watched+=list((BASE/'baseline_repairs').glob('*/*/run_1/native/*/evaluation/completed.json'))
            watched+=list((BASE/'execution_states').glob('*.json'))
            watched+=list((BASE/'targeted_repairs_v3').glob('*/*/evaluation/completed.json'))
            watched+=list((BASE/'baseline_repairs').glob('*/*/run_1/repair_status.json'))
            signature=[(str(p),digest(p)) for p in sorted(watched)]
            if signature!=globals().get('_last_signature'):
                update()
                _last_signature=signature
        if not args.watch:break
        time.sleep(120)
