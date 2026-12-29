#!/usr/bin/env python3
"""Run existing DeepFLR weights with canonical native-supported fixed chemistry."""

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
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers import BertConfig
from adapters.deepflr.benchmark import BenchmarkDataset, collate_benchmark
from adapters.deepflr.train_scratch import build_model,load_vocab,model_inputs
from adapters.deepflr.common import fixed_chemistry_decoration
from pipelines.prepare_data.benchmark_inputs.build_candidate_ions import parse_mgf,deepflr_theoretical,nearest_peak_intensities,normalize_deepflr
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest

p=argparse.ArgumentParser();p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
a=p.parse_args();a.output_root.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(8)
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
rows=read_tsv(a.input_root/'common/psm_manifest.tsv')
psms={r['spectrum_id']:r for r in rows}
assets={r['run_id']:r for r in read_tsv(a.input_root/'common/run_assets.tsv')}
scans=defaultdict(set)
for r in rows:scans[r['run_id']].add(int(r['native_scan']))
spectra={run:parse_mgf(Path(assets[run]['mgf_path']),wanted) for run,wanted in scans.items()}
checkpoint=ROOT/'results/PXD000138/pretrained_localization_benchmark_v1/deepflr/checkpoint.pt'
upstream=ROOT/'tools/DeepFLR';vocab=load_vocab(upstream/'phosT/phosT_vocab')
model=build_model(upstream,BertConfig()).to('cpu')
state=torch.load(checkpoint,map_location='cpu');model.load_state_dict(state['model_state_dict'],strict=True);model.eval()
allc=read_tsv(a.input_root/'common/candidate_manifest.tsv');records=[];selected=[];blocked=[];observed=[];targets=[]
native={'Oxidation':('M',2),'Carbamidomethyl':('C',3)}
for c in allc:
    psm=psms[c['spectrum_id']];seq=c['peptide_sequence'];d=np.zeros(len(seq),dtype=np.int8)
    mods=json.loads(c['other_modifications'])
    if any(m['name'] not in native for m in mods):
        blocked.append(dict(candidate_id=c['candidate_id'],psm_id=psm['psm_id'],reason='NO_NATIVE_HEAVY_ISOTOPE_VOCABULARY; no light spectrum substitution'));continue
    d=np.asarray(fixed_chemistry_decoration(seq,[int(site) for site in c['candidate_sites'].split(';')],mods),dtype=np.int8)
    mz,intensity=spectra[psm['run_id']][int(psm['native_scan'])]
    theoretical=deepflr_theoretical(seq,d)
    vector=nearest_peak_intensities(mz,intensity,theoretical,.02)
    vector=normalize_deepflr(vector)
    observed.append(vector);targets.append(theoretical)
    records.append(dict(spectrum_id=c['candidate_id'],sequence=seq,decoration=d.tolist(),charge=int(c['charge']),ions=np.zeros_like(vector)))
    selected.append(c)
scores=[];predictions=[]
# Predict each exact model input once; score every physical spectrum independently.
def model_key(record):
    return record['sequence'], tuple(record['decoration']), record['charge']
unique={}
for record in records:
    unique.setdefault(model_key(record), record)
unique_records=list(unique.values());prediction_cache={};validation_error=0.0
with torch.no_grad():
    for start in range(0,len(unique_records),64):
        chunk=unique_records[start:start+64]
        dataset=BenchmarkDataset(chunk,vocab)
        batch=collate_benchmark([dataset[i] for i in range(len(chunk))])
        prediction=model(**model_inputs(batch,torch.device('cpu')))['pred'].cpu().numpy()
        for j,record in enumerate(chunk):
            size=(len(record['sequence'])-1)*36
            prediction_cache[model_key(record)]=prediction[j,:size].reshape(-1).copy()
    # Verify against the original first physical-candidate batch before accepting reuse.
    baseline=BenchmarkDataset(records[:64],vocab)
    batch=collate_benchmark([baseline[i] for i in range(len(baseline))])
    direct=model(**model_inputs(batch,torch.device('cpu')))['pred'].cpu().numpy()
    for j,record in enumerate(records[:64]):
        cached=prediction_cache[model_key(record)]
        value=direct[j,:len(cached)]
        validation_error=max(validation_error,float(np.max(np.abs(value-cached))))
        if not np.allclose(value,cached,rtol=1e-4,atol=1e-5):
            raise RuntimeError('Exact-input prediction cache differs from original inference')
for k,c in enumerate(selected):
    v=prediction_cache[model_key(records[k])]
    x=observed[k].reshape(-1);den=float(np.linalg.norm(v)*np.linalg.norm(x))
    score=float(np.dot(v,x)/den) if den else 0.
    assert np.isfinite(score) and np.isfinite(v).all()
    predictions.append(v.reshape(-1,36));scores.append(dict(c,raw_score=score))
js(a.output_root/'prediction_cache_validation.json',dict(candidate_rows=len(records),
    unique_model_inputs=len(unique_records),checked_original_batch_rows=min(64,len(records)),
    max_absolute_difference=validation_error,rtol=1e-4,atol=1e-5,
    experimental_spectra_scored_independently=True,weights_changed=False))
summary=[];groups=defaultdict(list)
for r in scores:groups[r['spectrum_id']].append(r)
for sid,g in groups.items():
    g.sort(key=lambda r:(-r['raw_score'],int(r['candidate_sites'])))
    best=g[0]['raw_score'];top=[r for r in g if np.isclose(r['raw_score'],best,atol=1e-12)]
    runner=g[len(top)]['raw_score'] if len(top)<len(g) else None
    summary.append(dict(spectrum_id=sid,top_isoform_sets='|'.join(r['candidate_sites'] for r in top),
        predicted_sites=top[0]['candidate_sites'],status='success' if len(top)==1 else 'ambiguous',tie_count=len(top),
        top_score=best,score_margin=best-runner if runner is not None else 0,candidate_count=len(g)))
save(a.output_root/'candidate_scores.tsv',scores)
save(a.output_root/'localization_summary.tsv',summary)
save(a.output_root/'unsupported_candidates.tsv',blocked,columns=['candidate_id','psm_id','reason'])
def obj(items):
    arr=np.empty(len(items),dtype=object)
    for i,v in enumerate(items):arr[i]=v
    return arr
np.savez_compressed(a.output_root/'native_reference_arrays.npz',candidate_id=np.array([c['candidate_id'] for c in selected]),
    raw_predicted_intensities=obj(predictions),experimental_matched_intensities=obj(observed),reference_mz=obj(targets))
js(a.output_root/'completed.json',dict(input_psms=len(rows),processed_psms=len(summary),candidate_rows=len(scores),
    unsupported_candidates=len(blocked),checkpoint_sha256=digest(checkpoint),input_sha256=digest(a.input_root/'common/psm_manifest.tsv'),
    fixed_cam='native decoration 3',weights_changed=False,score_formula_changed=False,experimental_match_tolerance_da=.02,
    truth_used_for_scoring=False,reference_intensities='raw native network output',status='COMPLETED' if scores else 'BLOCKED_NO_NATIVE_SUPPORTED_CHEMISTRY'))
print(len(summary),len(scores),'completed',flush=True)
