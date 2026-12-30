#!/usr/bin/env python3
"""Fresh serial 90-cell rerun with immutable inputs, real measurements and receipts."""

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

import argparse,csv,json,os,platform,shutil,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
import psutil
import pandas as pd
from pipelines.run_localizers.verification_common import ROOT,METHODS,read_tsv,save,js,digest

DATASETS = ["PXD000138", "PXD031171", "PXD007058", "PXD014525",
            "PXD028601", "PXD008707", "PXD013210", "PXD000759"]

BASE=ROOT/'results/nine_method_benchmark/manuscript_rerun_v1'
PY=os.environ.get("PHOSLOC_PYTHON", "python")
SCRIPTS=CODE/'pipelines/run_localizers'
def now():return datetime.now(timezone.utc).isoformat()
def variant(ds,method):
    if ds in {'PXD006722','PXD004573'}:
        if method=='DeepFLR':return 'EXPLORATORY_ISOTOPE_MASS_INTENSITY_TRANSFER'
        if method=='DeepMS2-phospho':return 'AUTHOR_PDEEP2_ALLMOD_ALTERNATIVE'
    if method=='DeepRescore2':return 'FROZEN_PRETRAINED_RELOCALIZATION'
    return 'CURRENT_NATIVE_CONFIG'

def prepared_inputs():
    return ROOT/'results/nine_method_benchmark/manuscript_prepared_inputs'

def ensure_prepared_inputs():
    prepared=prepared_inputs()
    missing=[ds for ds in DATASETS if not (prepared/ds/'benchmark_psm.tsv').is_file()]
    if missing:
        subprocess.run([PY,str(CODE/'pipelines/prepare_data/assemble_localization_inputs.py')],check=True,cwd=CODE)
    still_missing=[ds for ds in DATASETS if not (prepared/ds/'benchmark_psm.tsv').is_file()]
    if still_missing:
        raise FileNotFoundError('Localization inputs were not assembled for: '+', '.join(still_missing))
    return prepared

def initialize():
    BASE.mkdir(parents=True,exist_ok=True)
    prepared=ensure_prepared_inputs()
    if not (BASE/'frozen_inputs'/DATASETS[0]/'benchmark_psm.tsv').is_file():
        shutil.copytree(prepared,BASE/'frozen_inputs',dirs_exist_ok=True)
    if (BASE/'manifest.json').exists():return
    versions=[]
    for folder in [CODE/'pipelines/run_localizers',CODE/'adapters/deepms2',CODE/'adapters']:
        for src in sorted(folder.rglob('*.py')):
            dest=BASE/'source_snapshot'/src.relative_to(CODE);dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest);versions.append(dict(path=str(src),sha256=digest(src),snapshot=str(dest)))
    js(BASE/'source_manifest.json',versions)
    order=['PXD014525','PXD028601','PXD007058','PXD013210','PXD008707','PXD000759','PXD031171','PXD000138']
    jobs=[dict(dataset=ds,method=m,repeat=r,method_variant=variant(ds,m)) for ds in order for m in METHODS
          for r in ((1,2,3) if ds in {'PXD000138','PXD031171'} else (1,))]
    js(BASE/'job_manifest.json',jobs)
    js(BASE/'manifest.json',dict(version='manuscript_rerun_v1',created_utc=now(),datasets=DATASETS,methods=METHODS,cells=len(DATASETS)*len(METHODS),jobs=len(jobs),
        input_version='manuscript_prepared_inputs',fresh_outputs_required=True,model_weights_changed=False,
        truth_rules='T1/T2/T3 unchanged',serial=True,cpu_affinity='first_four_available',threads=4,gpu='CPU_ONLY',
        resource_sampling_seconds=1,external_process_discovery_seconds=10,shared_host=True,
        cache='fresh generated outputs/references; immutable model files; OS page cache warm/uncontrolled',
        timing='canonical input to preparation, prediction/reference, native scoring, parsing; evaluation excluded; upstream dependencies included per invocation',
        limitations='Two DeepFLR heavy cells are exploratory, two DeepMS2 heavy cells use explicit pDeep2 alternative; timing cannot validate scientific assumptions',
        status='INITIALIZED',historical_results_modified=False))

def command(ds,m,inp,out):
    native=out/'native';target=native/m
    if ds in {'PXD006722','PXD004573'} and m=='DeepFLR':
        return [os.environ.get("DEEPFLR_PYTHON", "python"),str(SCRIPTS/'run_deepflr_isotope_mass_trial.py'),'--dataset',ds,'--input-root',str(inp),'--output-root',str(target)]
    if ds in {'PXD006722','PXD004573'} and m=='DeepMS2-phospho':
        return [PY,str(SCRIPTS/'run_deepms2_pdeep2_heavy.py'),'--dataset',ds,'--input-root',str(inp),'--output-root',str(target)]
    if m=='DeepFLR':return [os.environ.get("DEEPFLR_PYTHON", "python"),str(SCRIPTS/'run_finalization_deepflr.py'),'--input-root',str(inp),'--output-root',str(target)]
    if m in {'DeepMS2-phospho','LuciPHOr2'}:
        script='run_finalization_deepms2.py' if m=='DeepMS2-phospho' else 'run_finalization_luciphor.py'
        result=[PY,str(SCRIPTS/script),'--dataset',ds,'--input-root',str(inp),'--output-root',str(target)]
        return result+(['--regenerate-reference'] if m=='DeepMS2-phospho' else [])
    methods=['PhosphoRS',m] if m in {'PhosSight','DeepRescore2'} else [m]
    return [PY,str(SCRIPTS/'run_finalization_native.py'),'--dataset',ds,'--input-root',str(inp),'--output-root',str(native),'--methods',*methods]

def measure(job,inp,out):
    ds=job['dataset'];m=job['method'];out.mkdir(parents=True,exist_ok=True)
    if (out/'measurement.json').exists():raise RuntimeError('Cannot overwrite measurement')
    cmd=command(ds,m,inp,out);tag=str(out.relative_to(ROOT));tracked={};cpu={};peak=threads=samples=scans=0;discovery=-10
    env=dict(os.environ,PYTHONPATH=str(CODE)+":"+str(CODE/"src")+":"+str(ROOT),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='2')
    before=dict(utc=now(),load_average=os.getloadavg(),available_memory=psutil.virtual_memory().available,hostname=platform.node())
    started=time.monotonic();monitor_cpu=time.process_time()
    with (out/'driver.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while True:
            try:
                parent=psutil.Process(proc.pid)
                for q in [parent]+parent.children(recursive=True):tracked[q.pid]=q
            except psutil.Error:pass
            elapsed=time.monotonic()-started
            if elapsed-discovery>=10:
                for q in psutil.process_iter(['pid','cmdline']):
                    try:
                        if q.pid!=os.getpid() and tag in ' '.join(q.info['cmdline'] or []):tracked[q.pid]=q
                    except psutil.Error:pass
                discovery=elapsed;scans+=1
            rss=nt=0
            for pid,q in list(tracked.items()):
                try:
                    with q.oneshot():
                        rss+=q.memory_info().rss;nt+=q.num_threads();ct=q.cpu_times()
                        cpu[pid]=max(cpu.get(pid,0),ct.user+ct.system)
                except psutil.Error:tracked.pop(pid,None)
            peak=max(peak,rss);threads=max(threads,nt);samples+=1
            if proc.poll() is not None:break
            # Wake immediately on exit instead of rounding short runtimes up
            # to the next resource sample.
            try:proc.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
    wall=time.monotonic()-started;native=out/'native'/m
    summary=read_tsv(native/'localization_summary.tsv') if (native/'localization_summary.tsv').exists() else []
    rc=proc.returncode if proc.returncode else 0 if summary and (native/'completed.json').exists() else 2
    receipt=dict(job,utc=now(),returncode=rc,native_returncode=proc.returncode,wall_seconds=wall,
        cpu_seconds_sampled_lower_bound=sum(cpu.values()),peak_rss_bytes_sampled=peak,peak_threads=threads,samples=samples,
        monitor_cpu_seconds=time.process_time()-monitor_cpu,monitor_cpu_fraction=(time.process_time()-monitor_cpu)/wall,
        full_process_discovery_scans=scans,resource_sampling_seconds=1,process_discovery_seconds=10,
        resource_limitations='sampled process-tree RSS sum; shared pages may be double-counted; short-lived processes may be missed; not exclusive host',
        before=before,after=dict(utc=now(),load_average=os.getloadavg()),command=cmd,
        input_sha256=digest(inp/'benchmark_psm.tsv'),candidate_sha256=digest(inp/'common/candidate_manifest.tsv'),
        input_psms=len(read_tsv(inp/'benchmark_psm.tsv')),processed_psms=len(summary),
        historical_score_reuse=False,formal_timing_protocol='unified_rerun_v1',tool_runtime_complete=rc==0,
        scientific_status='EXPLORATORY_NOT_VALIDATED' if job['method_variant'].startswith('EXPLORATORY') else 'EXPLICIT_VARIANT' if job['method_variant'].startswith('AUTHOR') else 'PENDING_PSM_EVALUATION',
        evaluation_included_in_timing=False)
    js(out/'measurement.json',receipt)
    if rc==0:
        with (out/'evaluation.log').open('w') as log:
            ev=subprocess.run([PY,str(SCRIPTS/'evaluate_native_execution.py'),'--dataset',ds,'--method',m,'--input-root',str(inp),'--output-root',str(native)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        js(out/'evaluation_status.json',dict(returncode=ev.returncode,method_variant=job['method_variant'],
            result_scope=receipt['scientific_status'],formal_acceptance_claimed=False))
        dimensions=read_tsv(inp/'verified_truth.tsv')
        save(native/'evaluation/input_validation_dimensions.tsv',dimensions)
        phases=[]
        for path in [out/'native/execution_phases.csv',native/'reference_generation_phases.csv',native/'components/run_receipts.csv']:
            if path.exists():
                for row in pd.read_csv(path).to_dict('records'):phases.append(dict(row,source=str(path)))
        save(out/'stage_timings.csv',phases,columns=None if phases else ['phase','wall_seconds','source'])
        js(out/'timing_boundary.json',dict(total_tool_wall_seconds=wall,stage_timings=str(out/'stage_timings.csv'),
            stage_breakdown_status='PARTIAL_NATIVE_STAGE_TIMES' if phases else 'TOTAL_ONLY_NATIVE_STAGE_TIMES_NOT_EXPORTED',
            stage_times_must_not_be_summed_as_nonoverlapping_unless_proven=True,evaluation_outside_timer=True))
    return receipt

def refresh():
    jobs=json.loads((BASE/'job_manifest.json').read_text());statuses=[];resources=[];metrics=[];availability=[];blockers=[]
    for ds in DATASETS:
        for m in METHODS:
            tasks=[j for j in jobs if j['dataset']==ds and j['method']==m];done=[];failed=[];selected=None
            for j in tasks:
                out=BASE/'runs'/ds/m/f"repeat_{j['repeat']}"
                p=out/'measurement.json'
                if p.exists():
                    r=json.loads(p.read_text());resources.append(r)
                    (done if r['returncode']==0 else failed).append(r)
                    e=out/'native'/m/'evaluation/metrics.csv'
                    if e.exists() and selected is None and r['returncode']==0:
                        selected=out;v=pd.read_csv(e).iloc[0].to_dict();v.update(method_variant=j['method_variant'],result_scope=r['scientific_status']);metrics.append(v)
            active=BASE/'active_job.json';a=json.loads(active.read_text()) if active.exists() else {}
            running=a.get('dataset')==ds and a.get('method')==m and a.get('status')=='RUNNING'
            st='RUNNING' if running else 'COMPLETED' if len(done)==len(tasks) else 'FAILED' if failed else 'PARTIAL' if done else 'QUEUED'
            statuses.append(dict(dataset=ds,method=m,execution_status=st,repeats_completed=len(done),repeats_required=len(tasks),failed_repeats=len(failed),
                method_variant=variant(ds,m),prediction_status='AVAILABLE' if done else 'PENDING',evaluation_status='AVAILABLE' if selected else 'PENDING',
                accuracy_use='EXPLORATORY_ONLY' if variant(ds,m).startswith('EXPLORATORY') else 'SEPARATE_PREDICTOR_VARIANT' if variant(ds,m).startswith('AUTHOR') else 'CONDITIONAL_ON_PSM_VALIDITY',
                source=str(selected) if selected else '',formal_acceptance_status='NOT_AUTO_PROMOTED'))
            if selected:
                native=selected/'native'/m
                files=sorted(str(p) for p in native.rglob('*') if p.is_file())
                js(selected/'output_inventory.json',files)
                availability.append(dict(dataset=ds,method=m,output_inventory=str(selected/'output_inventory.json'),candidate_scores='AVAILABLE' if (native/'candidate_scores.tsv').exists() else 'NOT_AVAILABLE_NATIVE_EXPORT',
                    predictions=str(native/'localization_summary.tsv'),raw_native_products=str(native),experimental_spectra=str(BASE/'shared_spectra'/f'{ds}.parquet'),
                    method_variant=variant(ds,m)))
            for f in failed:blockers.append(dict(dataset=ds,method=m,repeat=f['repeat'],reason='NATIVE_EXECUTION_FAILED',log=str(BASE/'runs'/ds/m/f"repeat_{f['repeat']}"/'driver.log')))
    save(BASE/'benchmark_execution_status.csv',statuses);save(BASE/'benchmark_resource_usage.csv',resources)
    save(BASE/'benchmark_metrics.csv',metrics);save(BASE/'output_availability.csv',availability)
    site_rows=[];flr_rows=[]
    for s in statuses:
        if not s['source']:continue
        evaluation=Path(s['source'])/'native'/s['method']/'evaluation'
        for filename,target in [('site_metrics.csv',site_rows),('flr_retention.csv',flr_rows)]:
            path=evaluation/filename
            if path.exists() and path.stat().st_size>1:
                try:
                    data=pd.read_csv(path).to_dict('records')
                    for r in data:r.update(dataset=s['dataset'],method=s['method'],method_variant=s['method_variant'])
                    target.extend(data)
                except pd.errors.EmptyDataError:pass
    save(BASE/'benchmark_site_recovery.csv',site_rows);save(BASE/'benchmark_flr_retention.csv',flr_rows)
    save(BASE/'figure_analysis_readiness.csv',[dict(dataset=s['dataset'],method=s['method'],
        base_outputs=s['prediction_status'],evaluation=s['evaluation_status'],method_variant=s['method_variant'],
        formal_figures_executed=False,native_export_completeness='SEE_OUTPUT_INVENTORY') for s in statuses])
    save(BASE/'remaining_blockers.tsv',blockers,columns=['dataset','method','repeat','reason','log'])
    if metrics:
        df=pd.DataFrame(metrics)
        for field,name in [('top1_accuracy','accuracy'),('localization_coverage','coverage')]:
            df.pivot(index='dataset',columns='method',values=field).to_csv(BASE/f'benchmark_{name}_matrix.csv',na_rep='NA')
    if resources:
        df=pd.DataFrame([r for r in resources if r['returncode']==0])
        if len(df):df.groupby(['dataset','method']).wall_seconds.mean().unstack().to_csv(BASE/'benchmark_runtime_matrix.csv',na_rep='NA')
    progress=dict(utc=now(),cells_with_predictions=sum(s['prediction_status']=='AVAILABLE' for s in statuses),
        cells_with_evaluation=sum(s['evaluation_status']=='AVAILABLE' for s in statuses),fully_repeated_cells=sum(s['execution_status']=='COMPLETED' for s in statuses),
        measurements_completed=sum(r['returncode']==0 for r in resources),measurements_failed=sum(r['returncode']!=0 for r in resources),total_cells=len(DATASETS)*len(METHODS),total_jobs=len(jobs))
    js(BASE/'progress.json',progress)
    manifest=json.loads((BASE/'manifest.json').read_text())
    js(BASE/'benchmark_final_manifest.json',dict(manifest,progress=progress,complete=progress['fully_repeated_cells']==90,
        scientific_acceptance_complete=False,method_variants_require_separate_interpretation=True))
    report='# Unified ten-dataset nine-method rerun\n\n'+json.dumps(progress,ensure_ascii=False,indent=2)+'\n\n'
    report+='Fresh outputs only. Frozen input and source manifests are preserved. Primary prediction, PSM evaluation, candidate completeness, resource timing and scientific acceptance are separate. Two DeepMS2 heavy cells use an explicit pDeep2 alternative; two DeepFLR heavy cells are unvalidated isotope-intensity transfer trials. No automatic FINAL_VERIFIED claim is made. Known-sequence conditional metrics do not imply fabricated identification FDR.\n\n'
    report+='Timing includes preparation, model/reference generation, scoring, parsing and required upstream dependencies; post-run evaluation is excluded. CPU-only four-core affinity, shared host, warm/uncontrolled OS page cache, fresh generated outputs. Resource sampling is 1 s; cached process handles and external-process discovery every 10 s reduce monitor overhead. Measured monitor CPU is recorded. No formal figures or training are executed.\n'
    (BASE/'FINAL_BENCHMARK_REPORT.md').write_text(report)

def main():
    p=argparse.ArgumentParser();p.add_argument('--initialize-only',action='store_true');p.add_argument('--wait-pid',type=int);p.add_argument('--smoke-only',action='store_true');a=p.parse_args()
    initialize()
    if a.initialize_only:refresh();return
    if a.wait_pid:
        js(BASE/'supervisor.json',dict(pid=os.getpid(),status='WAIT_PREVIOUS_ACTIVE_MEASUREMENT',wait_pid=a.wait_pid,utc=now()))
        try:
            proc=psutil.Process(a.wait_pid)
            while proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE:time.sleep(5)
        except psutil.NoSuchProcess:pass
    if hasattr(os,'sched_getaffinity'):
        available=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,available[:4])
    # Fail closed when the source contract changes during the new campaign.
    def check_sources():
        for r in json.loads((BASE/'source_manifest.json').read_text()):
            if digest(Path(r['path']))!=r['sha256']:raise RuntimeError('Frozen source changed: '+r['path'])
    check_sources()
    smoke=BASE/'smoke_inputs/PXD014525'
    if not smoke.exists():
        shutil.copytree(BASE/'frozen_inputs/PXD014525',smoke)
        rows=read_tsv(smoke/'benchmark_psm.tsv')[:3];ids={r['psm_id'] for r in rows}
        save(smoke/'benchmark_psm.tsv',rows);save(smoke/'common/psm_manifest.tsv',rows)
        save(smoke/'verified_truth.tsv',[r for r in read_tsv(smoke/'verified_truth.tsv') if r['psm_id'] in ids])
        save(smoke/'common/candidate_manifest.tsv',[r for r in read_tsv(smoke/'common/candidate_manifest.tsv') if r['psm_id'] in ids])
    # LuciPHOr2 learns a noise model from input PSMs and needs the full small
    # cohort; it is validated at its first full-cell invocation below.
    smoke_methods=[m for m in METHODS if m!='LuciPHOr2']
    if not (BASE/'smoke_completed.json').exists():
        for m in smoke_methods:
            out=BASE/'smoke_runs'/m
            if (out/'measurement.json').exists():continue
            r=measure(dict(dataset='PXD014525',method=m,repeat=0,method_variant=variant('PXD014525',m)),smoke,out)
            if r['returncode']!=0:raise RuntimeError('Smoke failure: '+m)
        js(BASE/'smoke_completed.json',dict(methods=smoke_methods,psms=3,luciphor_validation='full first small cohort avoids invalid tiny modeling set',utc=now()))
    if a.smoke_only:return
    for job in json.loads((BASE/'job_manifest.json').read_text()):
        check_sources();ds=job['dataset'];m=job['method'];out=BASE/'runs'/ds/m/f"repeat_{job['repeat']}"
        if (out/'measurement.json').exists():continue
        js(BASE/'active_job.json',dict(job,status='RUNNING',utc=now()));refresh()
        js(BASE/'supervisor.json',dict(pid=os.getpid(),status='RUNNING',job=job,utc=now()))
        try:measure(job,BASE/'frozen_inputs'/ds,out)
        except Exception as e:
            js(out/'orchestration_error.json',dict(error=str(e),utc=now()))
        js(BASE/'active_job.json',dict(job,status='FINISHED',utc=now()));refresh()
    js(BASE/'supervisor.json',dict(pid=os.getpid(),status='QUEUE_FINISHED_CHECK_FAILURES',utc=now()))

if __name__=='__main__':main()
