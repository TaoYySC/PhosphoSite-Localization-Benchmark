#!/usr/bin/env python3
"""Explicit author-supported pDeep2 variant; never relabel a light library."""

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

import argparse,csv,json,os,re,subprocess,time,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest
from pipelines.run_localizers.correct_deepms2_oxidation import corrected_script
from pipelines.run_localizers.audit_deepms2_ties import native_top_candidates,phosphosites
from adapters.phossight.pretrained_workflow import write_holdout_mgf
from adapters.deepflr.common import RESIDUE_MASS

p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['PXD006722','PXD004573','PXD000138','PXD031171']);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--input-root',type=Path)
p.add_argument('--supported-charges',type=int,nargs='+',default=[2,3]);a=p.parse_args()
assert set(a.supported_charges)<=set(range(2,6)), 'Only real precursor charges 2 through 5 validated in this adapter'
inp=a.input_root or ROOT/'results/nine_method_benchmark/finalization_v1/frozen_inputs'/a.dataset
out=a.output_root.resolve();out.mkdir(parents=True,exist_ok=True)
if (out/'completed.json').exists():raise RuntimeError('Completed output is immutable; use a new attempt')
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[4:8] or sorted(os.sched_getaffinity(0))[:4])
rows=read_tsv(inp/'benchmark_psm.tsv');supported=[];unsupported=[]
names={'Oxidation':('Oxidation[M]','Oxidation',15.994915,'M'),
 'Carbamidomethyl':('Carbamidomethyl[C]','Carbamidomethyl',57.021464,'C'),
 'Label:13C(6)15N(2)':('Label_13C(6)15N(2)[K]','HeavyK8',8.014199,'K'),
 'Label:13C(6)15N(4)':('Label_13C(6)15N(4)[R]','HeavyR10',10.008269,'R')}
def fixed(row):
 mods=json.loads(row['other_modifications']);result=[]
 for m in mods:
  entry=names[m['name']];pos=int(m['position'])
  assert row['peptide_sequence'][pos-1]==entry[3]
  if 'mass_delta' in m:assert abs(float(m['mass_delta'])-entry[2])<1e-5
  result.append((pos,entry))
 assert len({pos for pos,_ in result})==len(result)
 return sorted(result)
def signature(row):return ';'.join(str(pos)+':'+entry[1] for pos,entry in fixed(row))
refs={};queries=[];mapping={}
for r in rows:
 if int(r['charge']) not in set(a.supported_charges):
  unsupported.append(dict(psm_id=r['psm_id'],reason='NATIVE_MATCHER_CHARGE_2_3_ONLY'));continue
 fixed(r);supported.append(r)
 for site in map(int,r['candidate_sites'].split(';')):
  seq=r['peptide_sequence'];mods=fixed(r)
  pmod=';'.join(['{},{}'.format(pos,entry[0]) for pos,entry in mods]+['{},Phospho[{}]'.format(site,seq[site-1])])
  nmod=';'.join(['{}{}({})'.format(seq[pos-1],pos,entry[1]) for pos,entry in mods]+['{}{}(Phospho)'.format(seq[site-1],site)])
  key=(seq,pmod,int(r['charge']))
  refs.setdefault(key,dict(reference_id='ref_'+str(len(refs)),sequence=seq,pdeep_modification=pmod,native_modification=nmod,charge=int(r['charge'])))
 site=int(r['candidate_sites'].split(';')[0]);ox={pos for pos,entry in fixed(r) if entry[1]=='Oxidation'}
 query=''.join(c+('*' if i==site else '')+('@' if i in ox else '') for i,c in enumerate(r['peptide_sequence'],1))
 queries.append(dict(file=r['run_id'],scan=r['native_scan'],charge=r['charge'],peptide=query,fixed_chemistry=signature(r)))
 title=f"{r['run_id']}.{r['native_scan']}.{r['native_scan']}"
 assert title not in mapping;mapping[title]=r
save(out/'unsupported_psms.tsv',unsupported,columns=['psm_id','reason'])
references=list(refs.values());js(out/'prediction_input.json',references)
with (out/'input.psm.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(queries[0]));w.writeheader();w.writerows(queries)
assets=pd.read_csv(inp/'common/run_assets.tsv',sep='\t');(out/'mgf').mkdir(exist_ok=True)
for run,g in pd.DataFrame(supported).groupby('run_id'):write_holdout_mgf(g,assets,out/'mgf'/(run+'.mgf'))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TF_CPP_MIN_LOG_LEVEL='3')
started=time.monotonic()
with (out/'prediction.log').open('w') as log:
 subprocess.run([os.environ.get("PDEEP_PYTHON", "python"),str(CODE/'pipelines/run_localizers/input_revision/predict_pdeep2_explicit.py'),
  '--input',str(out/'prediction_input.json'),'--output',str(out/'prediction.ions.json')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
prediction_seconds=time.monotonic()-started
native=ROOT/'tools/DeepMS2-phospho';(out/'msp').mkdir(exist_ok=True)
rscript=os.environ.get("RSCRIPT", "Rscript")
pkgs=os.environ.get("CONDA_PKGS_DIRS", "pkgs")
config=f".libPaths(c(Sys.glob('{pkgs}/r-*r45*/lib/R/library'),.libPaths()))\n"
config+=f"source({json.dumps(str(native/'code/init.R'))})\n"
config+="modification.delta.monoisotopic=c(modification.delta.monoisotopic,HeavyK8=8.014199,HeavyR10=10.008269)\n"
config+="modification.delta.average=c(modification.delta.average,HeavyK8=8.014199,HeavyR10=10.008269)\n"
# The official pDeep2 route states that models predicting phospho loss do not
# need synthetic neutral-loss optimization. Retain native budding and scorer.
generation=config+f"ions=rjson::fromJSON(file={json.dumps(str(out/'prediction.ions.json'))})\n"
generation+="spectra=ions.to.spectra.budding(ions,carbamidomethyl=FALSE,budding=0.1,budding.type=c('b','y','bp','yp'),budding.charge=c(1,2))\n"
generation+=f"write.msp(spectra,{json.dumps(str(out/'msp/heavy_pdeep2.msp'))})\n"
generation+="validation=do.call(rbind,lapply(seq_along(ions),function(i){x=ions[[i]];mz=fragment.ions.mz.1(x$peptide,modification=x$modification,type=c('b','y'),charge=c(1,2),loss=c(),carbamidomethyl=FALSE);data.frame(reference=i,label=names(mz),mz=as.numeric(mz))}))\n"
generation+=f"write.table(validation,{json.dumps(str(out/'reference_mass_validation.tsv'))},sep='\\t',row.names=FALSE,quote=FALSE)\n"
(out/'generate_reference.R').write_text(generation)
with (out/'reference.log').open('w') as log:subprocess.run([rscript,str(out/'generate_reference.R')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
# Compare every native b/y coordinate against an independent residue-prefix
# sum, with actual source isotope deltas at every affected position.
byreference={i+1:r for i,r in enumerate(references)};mass_checks=[]
for v in read_tsv(out/'reference_mass_validation.tsv'):
 ref=byreference[int(v['reference'])];seq=ref['sequence'];mass=np.array([RESIDUE_MASS[c] for c in seq])
 for item in ref['native_modification'].split(';'):
  m=re.fullmatch(r'[A-Z](\d+)\((\w+)\)',item);pos=int(m[1]);name=m[2]
  delta=79.966331 if name=='Phospho' else next(e[2] for e in names.values() if e[1]==name)
  mass[pos-1]+=delta
 m=re.fullmatch(r'([by])(\d+)\^(\d+)',v['label']);n=int(m[2]);z=int(m[3])
 # Native fragment.R explicitly uses (neutral_mass + charge) / charge.
 # Validate that existing convention without silently correcting the method.
 expected=(sum(mass[:n]) if m[1]=='b' else sum(mass[-n:])+18.010565)/z+1.0
 error=abs(float(v['mz'])-expected)
 assert error<2e-5,(ref,v,error)
 mass_checks.append(error)
js(out/'chemistry_validation.json',dict(references=len(references),fragment_coordinates_checked=len(mass_checks),maximum_absolute_error_da=max(mass_checks),
 native_heavy_features_preserved=True,light_reference_substitution=False,independent_native_mass_convention_check_passed=True,
 source_modification_position_features_verified=True,first_residue_feature_index_typo_fixed=True,
 native_fragment_charge_mass_convention='(neutral_mass + charge) / charge; retained upstream approximation, not exact proton mass',
 limitations=['Native neutral-loss and budding approximations retained; isotope-specific neutral-loss branching is not independently established',
 'AllMod model has explicit isotope composition features; isotope-specific training or accuracy is not claimed',
 'QE and NCE 0.30 are declared prediction settings, not inferred acquisition metadata']))
text=corrected_script((native/'code/scripts/spectral_matching.R').read_text())
assert text.count('psm = subset(psm, charge == 2 | charge == 3)')==1
text=text.replace('psm = subset(psm, charge == 2 | charge == 3)',
 'psm = subset(psm, charge %in% c('+','.join(map(str,a.supported_charges))+'))')
text=text.replace('psm = read_csv(psmFile)', "psm = read_csv(psmFile, na=character(), col_types=cols(file=col_character(), fixed_chemistry=col_character(), .default=col_guess()))")
for variable,path in [('referencePath',out/'msp'),('spectraPath',out/'mgf')]:
 text,n=re.subn(r'^'+variable+r' = .*$',lambda _:variable+' = '+json.dumps(str(path)),text,flags=re.MULTILINE);assert n==1
text=text.replace(r"sub('^(.*\\.[0-9]+\\.[0-9]+)\\.[0-9]* .*', '\\1', x$title)",r"sub('^(.*\\.[0-9]+\\.[0-9]+)\\.[0-9]+( .*)?$', '\\1', x$title)")
needle='precursorCharge = sapply(reference.spectra, function(x) as.integer(x$charge))'
key="""fixedChemistry = sapply(reference.spectra, function(x) {
  keep = !grepl('^Phospho',x$mods$name)
  if(!any(keep)) return('')
  pos = x$mods$pos[keep]; name = x$mods$name[keep]
  ix = order(pos)
  paste0(pos[ix], ':', name[ix], collapse=';')
})
"""
assert text.count(needle)==1;text=text.replace(needle,key+needle)
needle='    precursorCharge == charge &';assert text.count(needle)==1
text=text.replace(needle,needle+'\n      fixedChemistry == psm$fixed_chemistry[i] &')
(out/'spectral_matching_fixed.R').write_text(text)
(out/'run.R').write_text(config+f"setwd({json.dumps(str(out))})\nsource({json.dumps(str(out/'spectral_matching_fixed.R'))})\n")
with (out/'run.log').open('w') as log:subprocess.run([rscript,str(out/'run.R')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
groups=defaultdict(list)
with (out/'spectral_matching.result.csv').open() as f:
 for r in csv.DictReader(f):groups[r['spectrum']].append(r)
assert groups and len(groups)==len(supported),(len(groups),len(supported))
summary=[];scores=[]
for title,g in groups.items():
 psm=mapping[title];tops=sorted({phosphosites(r['peptide']) for r in native_top_candidates(g)})
 actual=[phosphosites(r['peptide']) for r in g];expected={(int(v),) for v in psm['candidate_sites'].split(';')}
 assert len(actual)==len(expected) and set(actual)==expected,(title,actual,expected)
 summary.append(dict(psm_id=psm['psm_id'],spectrum_id=psm['spectrum_id'],top_isoform_sets='|'.join(';'.join(map(str,t)) for t in tops),
  predicted_sites=';'.join(map(str,tops[0])),tie_count=len(tops),status='success' if len(tops)==1 else 'ambiguous',raw_score=g[0]['deltaScore'],candidate_set_complete=True))
 for r in g:scores.append(dict(psm_id=psm['psm_id'],spectrum_id=psm['spectrum_id'],candidate_sites=';'.join(map(str,phosphosites(r['peptide']))),raw_score=r['score'],candidate_rank=r['rank'],native_delta=r['deltaScore'],modified_peptide=r['peptide']))
save(out/'localization_summary.tsv',summary);save(out/'candidate_scores.tsv',scores)
checkpoint=ROOT/'tools/pDeep2_native/tf-models/model-180921-modloss/pretrain-180921-modloss-transfer-AllMod.ckpt.data-00000-of-00001'
js(out/'completed.json',dict(dataset=a.dataset,input_psms=len(rows),supported_psms=len(supported),processed_psms=len(summary),
 supported_precursor_charges=a.supported_charges,
 precursor_charge_policy='Actual source charges retained; native scalar-charge model input and same-charge reference matching; no charge substitution',
 method_variant='DeepMS2-phospho_author_supported_pDeep2_AllMod_explicit_chemistry',primary_DeepDIA_variant=False,
 heavy_chemistry_validated=True,weights_changed=False,score_formula_changed=False,input_sha256=digest(inp/'benchmark_psm.tsv'),
 first_residue_feature_index_typo_fixed=True,
 checkpoint_sha256=digest(checkpoint),candidate_scores=len(scores),prediction_seconds=prediction_seconds,wall_seconds=time.monotonic()-started,
 runtime_status='ORDINARY_EXECUTION_NOT_FORMAL_MEASUREMENT',limitations='Explicit pDeep2 variant; isotope-specific training and neutral-loss branching not established; prediction settings QE NCE0.30 declared'))
print(a.dataset,'DeepMS2-pDeep2',len(summary),'PSMs completed',flush=True)
