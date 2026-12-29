#!/usr/bin/env python3
"""Run explicit-chemistry native localization in a fresh revision directory."""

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

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from argparse import Namespace
from pipelines.run_localizers.verification_common import ROOT, read_tsv, save, js, digest
from adapters.phosphors.prepare_input import prepare as prepare_phosphors
from adapters.ptmprophet.prepare_input import prepare as prepare_ptm
from adapters.ascorepro.prepare_input import prepare as prepare_ascore
from adapters.andromeda.benchmark import run_shard, collect

P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--dataset',required=True)
P.add_argument('--input-root',required=True,type=Path)
P.add_argument('--output-root',required=True,type=Path)
P.add_argument('--methods',nargs='+',default=['PhosphoRS','PTMProphet','MaxQuant','PhosSight','DeepRescore2'])
A=P.parse_args()
rows=read_tsv(A.input_root/'common/psm_manifest.tsv')
assets={r['run_id']:r for r in read_tsv(A.input_root/'common/run_assets.tsv')}
groups=defaultdict(list)
for r in rows:groups[r['run_id']].append(r)
os.environ.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',CUDA_VISIBLE_DEVICES='')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
phase_file=A.output_root/'execution_phases.csv'
receipts=read_tsv(phase_file) if phase_file.suffix=='.tsv' and phase_file.exists() else __import__('pandas').read_csv(phase_file).to_dict('records') if phase_file.exists() else []
def run(name,cmd,work):
    work.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with (work/(name+'.log')).open('w') as f:
        subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
    receipts.append(dict(phase=name,wall_seconds=time.monotonic()-start,command=list(map(str,cmd))))
    save(A.output_root/'execution_phases.csv',receipts)

for method in A.methods:
    method_started=time.monotonic()
    output=A.output_root/method
    if (output/'completed.json').exists():
        print('REUSE '+method,flush=True);continue
    summaries=[];candidates=[]
    if method=='AScorePro':
        from pipelines.run_localizers.prepare_ascore_mzml import convert_one
        for runid,subset in groups.items():
            work=output/runid;work.mkdir(parents=True,exist_ok=True)
            native=output/'package/native/ascorepro'/runid;native.mkdir(parents=True,exist_ok=True)
            manifest=native/'psm_manifest.tsv';save(manifest,subset)
            scans=output/'spectra'/runid/(runid+'.ascorepro.mzML')
            prepare_ascore(Namespace(manifest=manifest,output_dir=native,scans_path=str(scans),
                tool_output_path=str(work/'top_summary.tsv'),tool_peptides_path=str(native/'peptides.tsv'),
                tool_candidate_output_path=str(work/'native_candidates.tsv'),tool_error_output_path=str(work/'errors.tsv'),max_peptides=1000))
            asset=dict(assets[runid],mzml_path=assets[runid]['indexed_mzml_path'])
            convert_one(asset,output/'package',output/'spectra')
            run('AScorePro_'+runid,[os.environ.get("DOTNET_BIN", "dotnet"),ROOT/'results/AScorePro/benchmark_patched/build/AScorePro.dll','-j',native/'options.json'],work)
            run('parse_'+runid,[sys.executable,'-m','adapters.ascorepro.parse_patched_output','--input-dir',native,
                '--top-output',work/'top_summary.tsv','--candidate-output',work/'native_candidates.tsv','--error-output',work/'errors.tsv',
                '--output-dir',work/'benchmark','--parameter-set-id','finalization_source_windows_explicit_chemistry'],work)
            summaries.extend(read_tsv(work/'benchmark/localization_summary.tsv'));candidates.extend(read_tsv(work/'benchmark/candidates.tsv'))
        save(output/'localization_summary.tsv',summaries);save(output/'candidate_scores.tsv',candidates)
    elif method in {'PhosphoRS','PTMProphet'}:
        for runid,subset in groups.items():
            work=output/runid;work.mkdir(parents=True,exist_ok=True)
            manifest=work/'psm_manifest.tsv';save(manifest,subset)
            if method=='PhosphoRS':
                prepare_phosphors(Namespace(manifest=manifest,mgf=Path(assets[runid]['mgf_path']),output_dir=work,
                    max_isoforms=200,max_ptm=20,mass_tolerance=.02,neutral_loss=False,fixed_carbamidomethyl_c=False))
                inside='/work/'+str(work.relative_to(ROOT))
                run(method+'_'+runid,['docker','run','--rm','--cpus=8','--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),'-u',f'{os.getuid()}:{os.getgid()}','-v',str(ROOT)+':/work',
                    '-w','/work/data/PhosSight/tools/phosphors-mono','mono:6.12.0.182','mono','phosphoRS-mono.exe',
                    '-i',inside+'/input.xml','-o',inside+'/phosphors.csv'],work)
                run('parse_'+runid,[sys.executable,'-m','adapters.phosphors.parse_output','--input-dir',work,
                    '--output-csv',work/'phosphors.csv','--output-dir',work/'benchmark','--parameter-set-id','finalization_explicit_source_chemistry'],work)
                score=work/'benchmark/candidate_scores.tsv'
            else:
                inp=work/(runid+'.benchmark.pepXML');raw=work/'output.mod.pepXML'
                prepare_ptm(Namespace(manifest=manifest,mzml=Path(assets[runid]['indexed_mzml_path']),output=inp,analysis_date='2026-12-01T00:00:00Z'))
                run(method+'_'+runid,[ROOT/'results/PTMProphet/reproduction/build/PTMProphetParser','MINPROB=0','KEEPOLD','EM=2','MAXTHREADS=8',
                    'STY:79.966331:-97.976896',inp,raw],work)
                run('parse_'+runid,[sys.executable,'-m','adapters.ptmprophet.parse_output','--input-dir',work,
                    '--output-pepxml',raw,'--output-dir',work/'benchmark','--parameter-set-id','finalization_explicit_source_chemistry',
                    '--ptm-name','STY:79.966331:-97.976896'],work)
                score=work/'benchmark/site_probabilities.tsv'
            summaries.extend(read_tsv(work/'benchmark/localization_summary.tsv'));candidates.extend(read_tsv(score))
        save(output/'localization_summary.tsv',summaries);save(output/'candidate_scores.tsv',candidates)
    elif method=='MaxQuant':
        output.mkdir(parents=True,exist_ok=True)
        config=output/'config.json';js(config,dict(Tolerance=20,ToleranceUnit='ppm',Topx=10,HigherCharges=True,IncludeWater=True,IncludeAmmonia=True))
        for runid,subset in groups.items():
            for r in subset:r['source_mgf']=assets[runid]['mgf_path']
            run_shard(subset[0]['raw_file'],subset,output,os.environ.get("DOTNET_BIN", "dotnet"),
                ROOT/'results/nine_method_benchmark/recovery_v1/PXD006722/MaxQuant_v2/build/bin/Localize.dll',config,False)
        ids={(r['spectrum_id'],r['candidate_sites']):r['candidate_id'] for r in read_tsv(A.input_root/'common/candidate_manifest.tsv')}
        collect(rows,ids,output,'finalization_explicit_source_chemistry')
        save(output/'localization_summary.tsv',read_tsv(output/'benchmark/localization_summary.tsv'))
        save(output/'candidate_scores.tsv',read_tsv(output/'benchmark/candidate_scores.tsv'))
    elif method=='PhosSight':
        run('PhosSight_all_components',[sys.executable,CODE/'pipelines/run_localizers/input_revision/run_recovery_phossight_revised.py',
            '--dataset',A.dataset,'--input-root',A.input_root,'--output-root',output,'--phosphors-root',A.output_root/'PhosphoRS'],output)
    elif method=='DeepRescore2':
        components=A.output_root/'PhosSight/components'
        if not (components/'pdeep3_candidate_scores.tsv').exists():
            component_root=output/'predictors'
            run('DeepRescore2_native_predictors',[sys.executable,CODE/'pipelines/run_localizers/input_revision/run_recovery_phossight_revised.py',
                '--dataset',A.dataset,'--input-root',A.input_root,'--output-root',component_root,
                '--components-only','--skip-phosdetect'],output)
            components=component_root/'components'
        run('DeepRescore2_fusion',[sys.executable,'-m','adapters.deeprescore2.normalize_deeprescore2',
            '--dataset',A.dataset,'--benchmark-psm',A.input_root/'benchmark_psm.tsv',
            '--phosphors-candidates',A.output_root/'PhosphoRS/candidate_scores.tsv',
            '--autort-candidates',components/'autort_candidate_scores.tsv',
            '--pdeep-candidates',components/'pdeep3_candidate_scores.tsv','--output-root',output/'native','--variant','full',
            *(['--pxd000138-scope','all'] if A.dataset=='PXD000138' else [])],output)
        native=output/'native/DeepRescore2_frozen_pretrained'/A.dataset/'full'
        summaries=read_tsv(native/'standardized_predictions.tsv');candidates=read_tsv(native/'candidate_scores.tsv')
        from adapters.deeprescore2.normalize_deeprescore2 import canonicalize_spectrum_id
        original_ids={canonicalize_spectrum_id(r['spectrum_id']):r['spectrum_id'] for r in rows}
        for r in summaries:
            r['spectrum_id']=original_ids[r['spectrum_id']]
            r['top_isoform_sets']=r['predicted_sites'].replace(';','|');r['status']='success' if r['tie_count']=='1' else 'ambiguous'
        for r in candidates:
            r['spectrum_id']=original_ids[r['spectrum_id']]
            r['score']=r['autort_pDeep_Prob']
        save(output/'localization_summary.tsv',summaries);save(output/'candidate_scores.tsv',candidates)
    else:raise ValueError('Native runner not implemented: '+method)
    js(output/'completed.json',dict(dataset=A.dataset,method=method,psms=len(rows),
        wall_seconds=time.monotonic()-method_started,timing_scope='ordinary native preparation+execution+parse; any upstream component scores are separate dependencies',
        input_sha256=digest(A.input_root/'common/psm_manifest.tsv'),candidate_sha256=digest(A.input_root/'common/candidate_manifest.tsv'),
        source_assets_sha256=digest(A.input_root/'common/run_assets.tsv'),truth_used_for_scoring=False,
        method_variant='frozen_pretrained' if method=='DeepRescore2' else 'existing_native_algorithm',
        native_weights_or_formula_changed=False))
    print('DONE '+method,flush=True)
