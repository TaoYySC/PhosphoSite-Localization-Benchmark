#!/usr/bin/env python3
"""Basic execution only: native light prediction + explicit isotope mass coordinates.

This does not establish native heavy prediction or validated intensity transfer.
Never auto-promote these outputs into the formal benchmark.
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

import argparse,json,os,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from transformers import BertConfig
from adapters.deepflr.benchmark import BenchmarkDataset,collate_benchmark
from adapters.deepflr.train_scratch import build_model,load_vocab,model_inputs
from adapters.deepflr.common import ION_SCHEMA,sha256_json
from adapters.deepflr.isotope_mass_trial import trial_coordinates
from pipelines.prepare_data.benchmark_inputs.build_candidate_ions import parse_mgf,nearest_peak_intensities,normalize_deepflr
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest

p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['PXD004573','PXD006722'],required=True)
p.add_argument('--output-root',type=Path,required=True);p.add_argument('--limit-psms',type=int);p.add_argument('--input-root',type=Path)
a=p.parse_args();out=a.output_root.resolve()
if out.exists():raise RuntimeError('Use a fresh output directory for each trial')
out.mkdir(parents=True);started=time.monotonic()
affinity=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,affinity[4:8] or affinity[:4]);torch.set_num_threads(4)
inp=a.input_root or ROOT/'results/nine_method_benchmark/finalization_v1/frozen_inputs'/a.dataset
rows=read_tsv(inp/'common/psm_manifest.tsv')
if a.limit_psms:rows=rows[:a.limit_psms]
psms={r['spectrum_id']:r for r in rows};assert len(psms)==len(rows)
all_candidates=[c for c in read_tsv(inp/'common/candidate_manifest.tsv') if c['spectrum_id'] in psms]
assert len({c['candidate_id'] for c in all_candidates})==len(all_candidates)
assets={r['run_id']:r for r in read_tsv(inp/'common/run_assets.tsv')};wanted=defaultdict(set)
for r in rows:wanted[r['run_id']].add(int(r['native_scan']))
spectra={run:parse_mgf(Path(assets[run]['mgf_path']),scans) for run,scans in wanted.items()}
assert all(set(spectra[run])==scans for run,scans in wanted.items())
checkpoint=ROOT/'results/PXD000138/pretrained_localization_benchmark_v1/deepflr/checkpoint.pt'
checkpoint_hash=digest(checkpoint);upstream=ROOT/'tools/DeepFLR'
vocab=load_vocab(upstream/'phosT/phosT_vocab');model=build_model(upstream,BertConfig()).to('cpu')
state=torch.load(checkpoint,map_location='cpu');model.load_state_dict(state['model_state_dict'],strict=True);model.eval()
records=[];vectors=[];heavy_coordinates=[];light_coordinates=[];keys=[];chemistry=[]
for c in all_candidates:
    seq=c['peptide_sequence'];mods=json.loads(c['other_modifications']);sites=list(map(int,c['candidate_sites'].split(';')))
    decoration,light,heavy=trial_coordinates(seq,sites,mods)
    psm=psms[c['spectrum_id']];mz,intensity=spectra[psm['run_id']][int(psm['native_scan'])]
    vector=normalize_deepflr(nearest_peak_intensities(mz,intensity,heavy,.02))
    assert np.isfinite(vector).all() and np.all(np.isfinite(heavy)==np.isfinite(light))
    records.append(dict(spectrum_id=c['candidate_id'],sequence=seq,decoration=decoration.tolist(),charge=int(c['charge']),ions=np.zeros_like(vector)))
    vectors.append(vector);heavy_coordinates.append(heavy);light_coordinates.append(light)
    keys.append(sha256_json(dict(sequence=seq,charge=int(c['charge']),phospho_sites=sites,source_fixed_modifications=mods,
        checkpoint_sha256=checkpoint_hash,adapter='isotope_mass_trial_v1',tolerance_da=.02)))
    chemistry.append(dict(candidate_id=c['candidate_id'],reference_identity=keys[-1],source_other_modifications=c['other_modifications'],
        native_model_decoration=json.dumps(decoration.tolist()),model_has_native_isotope_input=False,
        physical_isotope_mass_coordinates=True,intensity_transfer_validated=False,isotope_neutral_loss_validated=False))
save(out/'candidate_input_contract.tsv',chemistry)
scores=[];predictions=[];matching=[]
def model_key(r):return (r['sequence'],tuple(r['decoration']),r['charge'])
unique={}
for r in records:unique.setdefault(model_key(r),r)
unique_records=list(unique.values());prediction_cache={}
with torch.no_grad():
    for start in range(0,len(unique_records),64):
        subset=unique_records[start:start+64];dataset=BenchmarkDataset(subset,vocab)
        batch=collate_benchmark([dataset[i] for i in range(len(dataset))])
        output=model(**model_inputs(batch,torch.device('cpu')))['pred'].cpu().numpy()
        for j,r in enumerate(subset):
            size=(len(r['sequence'])-1)*36
            prediction_cache[model_key(r)]=output[j,:size].reshape(-1).copy()
        print(a.dataset,'unique model inputs',min(start+64,len(unique_records)),'/',len(unique_records),flush=True)
    for start in range(0,len(records),64):
        for j,c in enumerate(all_candidates[start:start+64]):
            k=start+j;prediction=prediction_cache[model_key(records[k])]
            observed=vectors[k].reshape(-1);den=float(np.linalg.norm(prediction)*np.linalg.norm(observed))
            score=float(np.dot(prediction,observed)/den) if den else 0.
            assert np.isfinite(prediction).all() and np.isfinite(score)
            predictions.append(prediction.reshape(-1,36));scores.append(dict(c,raw_score=score,reference_identity=keys[k],
                candidate_score_status='BASIC_TRIAL_INTENSITY_TRANSFER_UNVALIDATED',matched_channels=int(np.count_nonzero(observed))))
            psm=psms[c['spectrum_id']];mz,intensity=spectra[psm['run_id']][int(psm['native_scan'])]
            for rr,cc in zip(*np.nonzero(vectors[k])):
                target=heavy_coordinates[k][rr,cc];right=int(np.searchsorted(mz,target));options=[v for v in [right-1,right] if 0<=v<len(mz)]
                ix=min(options,key=lambda v:abs(mz[v]-target));assert abs(mz[ix]-target)<=.02
                matching.append(dict(candidate_id=c['candidate_id'],cleavage=int(rr)+1,channel=ION_SCHEMA[cc],
                    light_coordinate_mz=float(light_coordinates[k][rr,cc]),heavy_coordinate_mz=float(target),
                    experimental_mz=float(mz[ix]),experimental_intensity=float(intensity[ix]),mass_error_da=float(mz[ix]-target),
                    loss_contains_nitrogen='n' in ION_SCHEMA[cc][1:-1],isotope_neutral_loss_branching_validated=False))
        print(a.dataset,'candidates',min(start+64,len(records)),'/',len(records),flush=True)
groups=defaultdict(list)
for r in scores:groups[r['spectrum_id']].append(r)
summary=[]
for sid,g in groups.items():
    expected=[c['candidate_sites'] for c in all_candidates if c['spectrum_id']==sid]
    assert sorted(r['candidate_sites'] for r in g)==sorted(expected)
    g.sort(key=lambda r:(-r['raw_score'],int(r['candidate_sites'])))
    top=[r for r in g if np.isclose(r['raw_score'],g[0]['raw_score'],atol=1e-12)]
    second=g[len(top)]['raw_score'] if len(top)<len(g) else g[0]['raw_score']
    summary.append(dict(psm_id=psms[sid]['psm_id'],spectrum_id=sid,top_isoform_sets='|'.join(r['candidate_sites'] for r in top),
        predicted_sites=top[0]['candidate_sites'],tie_count=len(top),top_score=g[0]['raw_score'],score_margin=g[0]['raw_score']-second,
        candidate_count=len(g),status='BASIC_TRIAL_UNVALIDATED',benchmark_eligible=False))
assert len(summary)==len(rows) and len(scores)==len(all_candidates)
save(out/'candidate_scores.tsv',scores);save(out/'localization_summary.tsv',summary);save(out/'peak_matching_records.tsv',matching)
def objects(items):
    result=np.empty(len(items),dtype=object)
    for i,item in enumerate(items):result[i]=item
    return result
np.savez_compressed(out/'trial_reference_arrays.npz',candidate_id=np.array([c['candidate_id'] for c in all_candidates]),
    reference_identity=np.array(keys),native_light_model_prediction=objects(predictions),
    experimental_matched_vector=objects(vectors),heavy_reference_mz=objects(heavy_coordinates),light_reference_mz=objects(light_coordinates))
assert digest(checkpoint)==checkpoint_hash
js(out/'completed.json',dict(dataset=a.dataset,status='BASIC_RUN_COMPLETED_UNVALIDATED_ADAPTER',input_psms=len(rows),processed_psms=len(summary),
    candidate_rows=len(scores),all_candidate_sets_complete=True,physical_spectra_extracted=len(rows),matched_peak_records=len(matching),
    psm_with_nonzero_score=sum(max(r['raw_score'] for r in g)>0 for g in groups.values()),
    checkpoint_sha256=checkpoint_hash,input_sha256=digest(inp/'benchmark_psm.tsv'),candidate_sha256=digest(inp/'common/candidate_manifest.tsv'),
    weights_changed=False,score_formula_changed=False,truth_loaded=False,formal_benchmark_eligible=False,
    unique_model_inputs=len(unique_records),prediction_reuse_scope='identical sequence, native decoration, charge within one immutable model invocation; physical isotope coordinates and experimental scores remain candidate-specific',
    native_heavy_prediction_claimed=False,intensity_transfer_validated=False,isotope_neutral_loss_branching_validated=False,
    assumption='Unlabelled native-model relative intensities transferred to source-specific isotope mass coordinates; not validated using paired experimental spectra',
    wall_seconds=time.monotonic()-started,formal_runtime_measured=False,limited_psm_trial=a.limit_psms,
    source_sha256={p:digest(Path(__file__).resolve().parents[2]/p) for p in ['pipelines/run_localizers/run_deepflr_isotope_mass_trial.py','adapters/deepflr/isotope_mass_trial.py']},
    next_step='Independent light/heavy paired-spectrum validation before any formal acceptance or primary result promotion'))
print('BASIC_RUN_COMPLETE',a.dataset,len(summary),len(scores),flush=True)
