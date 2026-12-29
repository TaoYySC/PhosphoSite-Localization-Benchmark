"""Repair demonstrated adapter defects, preserving original native outputs."""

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
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from lxml import etree as E
from pyteomics import mzml

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest

BASE=ROOT/'results/nine_method_benchmark/input_revision_v2'
OUT=BASE/'targeted_repairs_v3'
PY=sys.executable

def command(args,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as handle:
        subprocess.run(list(map(str,args)),cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)

def evaluate(ds,method,inp,out):
    command([PY,HERE.parent/'evaluate_native_execution.py','--dataset',ds,'--method',method,
        '--input-root',inp,'--output-root',out],out/'evaluation.log')

def deeprescore():
    ds='PXD000138';method='DeepRescore2';out=OUT/ds/method
    out.mkdir(parents=True,exist_ok=True)
    inp=BASE/'full_inputs'/ds
    inputs=read_tsv(inp/'benchmark_psm.tsv')
    phosphors=BASE/'assembled_results'/ds/'PhosphoRS/component_runs.json'
    sources=json.loads(phosphors.read_text())['native_sources']
    frames=[pd.read_csv(Path(s)/'candidate_scores.tsv',sep='\t') for s in sources]
    pd.concat(frames,ignore_index=True).to_csv(out/'phosphors_candidates.tsv',sep='\t',index=False)
    component_roots=[BASE/'baseline_repairs/PXD000138/PhosSight/run_1/native/PhosSight/components',
        BASE/'runs/PXD000138/PhosSight/run_1/native/PhosSight/components']
    for name in ['autort_candidate_scores.tsv','pdeep3_candidate_scores.tsv']:
        frames=[pd.read_csv(p/name,sep='\t') for p in component_roots]
        pd.concat(frames,ignore_index=True).to_csv(out/name,sep='\t',index=False)
    started=time.monotonic()
    command([PY,'-m','adapters.deeprescore2.normalize_deeprescore2','--dataset',ds,
        '--benchmark-psm',inp/'benchmark_psm.tsv','--phosphors-candidates',out/'phosphors_candidates.tsv',
        '--autort-candidates',out/'autort_candidate_scores.tsv','--pdeep-candidates',out/'pdeep3_candidate_scores.tsv',
        '--output-root',out/'native','--variant','full','--pxd000138-scope','all'],out/'native_fusion.log')
    native=out/'native/DeepRescore2_frozen_pretrained'/ds/'full'
    summaries=read_tsv(native/'standardized_predictions.tsv');candidates=read_tsv(native/'candidate_scores.tsv')
    assert len(summaries)==len(inputs)==66945
    for r in summaries:
        r['top_isoform_sets']=r['predicted_sites'].replace(';','|')
        r['status']='success' if r['tie_count']=='1' else 'ambiguous'
    for r in candidates:r['score']=r['autort_pDeep_Prob']
    save(out/'localization_summary.tsv',summaries);save(out/'candidate_scores.tsv',candidates)
    js(out/'completed.json',dict(input_sha256=digest(inp/'benchmark_psm.tsv'),processed_psms=len(summaries),
        repair='Remove inadvertent holdout-only scope; reuse identical native component scores',
        native_formula_changed=False,truth_used_for_scoring=False,training_performed=False))
    js(out/'repair_execution.json',dict(ordinary_wall_seconds=time.monotonic()-started,
        formal_timing_protocol='ORDINARY_SCOPE_REPAIR_COMPONENT_REUSE',controlled_comparable_timing=False))
    evaluate(ds,method,inp,out)

def ascore(ds='PXD004573'):
    method='AScorePro';out=OUT/ds/method
    out.mkdir(parents=True,exist_ok=True)
    inp=BASE/'full_inputs'/ds
    rows=read_tsv(inp/'common/psm_manifest.tsv')
    charges={}
    for r in rows:
        scan=int(r['native_scan']);charge=int(r['charge'])
        assert scan not in charges or charges[scan]==charge,'Multiple charges require separate physical-spectrum views'
        charges[scan]=charge
    old=ROOT/'results/nine_method_benchmark/unified_rerun_v1/runs'/ds/method/'repeat_1/native'/method
    options=json.loads(next(old.glob('package/native/ascorepro/*/options.json')).read_text())
    source=Path(options['scans']);target=out/'charge_restored.mzML'
    tree=E.parse(str(source));ns={'m':'http://psi.hupo.org/ms/mzml'}
    audits=[]
    for spectrum in tree.findall('.//m:spectrum',ns):
        scan=int(spectrum.get('id').split('scan=')[-1]);ions=spectrum.findall('.//m:selectedIon',ns)
        assert len(ions)==1
        charge=charges[scan];existing=ions[0].find('m:cvParam[@accession="MS:1000041"]',ns)
        if existing is not None:
            assert int(existing.get('value'))==charge
        else:
            E.SubElement(ions[0],'{'+ns['m']+'}cvParam',cvRef='PSI-MS',accession='MS:1000041',name='charge state',value=str(charge))
        audits.append(dict(scan=scan,source_charge_present=existing is not None,restored_charge=charge,
            evidence_psm_id=next(r['psm_id'] for r in rows if int(r['native_scan'])==scan)))
    tree.write(str(target),xml_declaration=True,encoding='UTF-8')
    with mzml.MzML(str(source),use_index=False) as a,mzml.MzML(str(target),use_index=False) as b:
        for before,after in zip(a,b):
            assert before['id']==after['id']
            for key in ['m/z array','intensity array']:np.testing.assert_array_equal(before[key],after[key])
    save(out/'charge_source_audit.tsv',audits)
    options.update(scans=str(target),out=str(out/'top_summary.tsv'),candidate_out=str(out/'native_candidates.tsv'),error_out=str(out/'errors.tsv'))
    js(out/'options.json',options)
    started=time.monotonic()
    command([os.environ.get("DOTNET_BIN", "dotnet"),ROOT/'results/AScorePro/benchmark_patched/build/AScorePro.dll','-j',out/'options.json'],out/'native.log')
    native_input=next(old.glob('package/native/ascorepro/*/options.json')).parent
    command([PY,'-m','adapters.ascorepro.parse_patched_output','--input-dir',native_input,
        '--top-output',out/'top_summary.tsv','--candidate-output',out/'native_candidates.tsv','--error-output',out/'errors.tsv',
        '--output-dir',out/'benchmark','--parameter-set-id','source_psm_charge_restored_no_score_changes'],out/'parse.log')
    summaries=read_tsv(out/'benchmark/localization_summary.tsv');scores=read_tsv(out/'benchmark/candidates.tsv')
    assert len(summaries)==len(rows)
    assert any(int(r['ions_total'])>0 for r in scores),'No theoretical ions after charge restoration'
    save(out/'localization_summary.tsv',summaries);save(out/'candidate_scores.tsv',scores)
    js(out/'completed.json',dict(input_sha256=digest(inp/'benchmark_psm.tsv'),processed_psms=len(summaries),
        repair='Restore missing mzML precursor charge from exact frozen PSM identity; experimental peaks unchanged',
        fabricated_charge=False,native_formula_changed=False,truth_used_for_scoring=False))
    js(out/'repair_execution.json',dict(ordinary_wall_seconds=time.monotonic()-started,
        formal_timing_protocol='ORDINARY_PRECURSOR_CHARGE_REPAIR',controlled_comparable_timing=False))
    evaluate(ds,method,inp,out)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,set(range(32,48)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(lambda f:f(),[deeprescore,ascore]):print('Repair completed',flush=True)
