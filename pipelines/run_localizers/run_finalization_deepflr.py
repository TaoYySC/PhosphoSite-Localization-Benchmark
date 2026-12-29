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
torch.set_num_threads(4)
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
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
with torch.no_grad():
    for start in range(0,len(records),64):
        batch=collate_benchmark([BenchmarkDataset(records[start:start+64],vocab)[i] for i in range(len(records[start:start+64]))])
        prediction=model(**model_inputs(batch,torch.device('cpu')))['pred'].cpu().numpy()
        for j,c in enumerate(selected[start:start+64]):
            k=start+j;size=(len(c['peptide_sequence'])-1)*36;v=prediction[j,:size].reshape(-1)
            x=observed[k].reshape(-1);den=float(np.linalg.norm(v)*np.linalg.norm(x))
            score=float(np.dot(v,x)/den) if den else 0.
            assert np.isfinite(score) and np.isfinite(v).all()
            predictions.append(v.reshape(-1,36));scores.append(dict(c,raw_score=score))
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
