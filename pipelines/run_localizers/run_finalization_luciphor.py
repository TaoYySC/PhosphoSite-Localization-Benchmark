#!/usr/bin/env python3
"""Run LuciPHOr2 with observed source confidence, fixed chemistry and native exports."""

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

import argparse,json,os,re,subprocess,sys
from pathlib import Path
from collections import defaultdict
from lxml import etree as E
from pyteomics.mass import std_aa_mass
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest
from adapters.phossight.pretrained_workflow import write_holdout_mgf
from pipelines.run_localizers.prepare_finalization_sources import source_mods
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
a=p.parse_args();a.output_root.mkdir(parents=True,exist_ok=True)
rows=read_tsv(a.input_root/'benchmark_psm.tsv');bykey={(r['native_scan'],r['charge'],r['peptide_sequence']):r for r in rows}
byraw={(r['raw_file'],r['native_scan'],r['charge'],r['peptide_sequence']):r for r in rows}
if a.dataset=='PXD013210':
    path=ROOT/'tools/synthetic_dda_mapping_validation/resolution_round4/originals/PXD013210/xtandem/TTB20160722_ISBHJOMXX001872_r01.pep.xml'
    mode=3;threshold=20
elif a.dataset=='PXD004573':
    path=ROOT/'results/nine_method_benchmark/recovery_v1/PXD004573/verified_source/dda_iprophet.pep.xml'
    mode=0;threshold=.95
else:
    path=None;mode=0;threshold=.95
scores={}
if path is None:
    for r in rows:
        try:
            pep=float(r.get('identification_pep') or r.get('identification_PEP',''))
            if 0<=pep<=1:scores[r['psm_id']]=1-pep
        except ValueError:pass
    if len(scores)==len(rows):
        path=a.input_root/'common/psm_manifest.tsv';xml=False
    elif a.dataset=='PXD031171':
        path=ROOT/'tools/synthetic_dda_mapping_validation/resolution_round4/PXD031171_native_scan_mapping.tsv'
        mapping={r['psm_id']:r for r in read_tsv(path)};scores={}
        mode=4;threshold=2.0;xml=False
        for r in rows:
            original=mapping.get(r['psm_id'],{})
            try:scores[r['psm_id']]=float(original['xcorr'])
            except (ValueError,KeyError):pass
    else:
        path=ROOT/f'results/{a.dataset}/formal/unified_search/normalized/msfragger_target_psm.tsv'
        mode=3;threshold=20;xml=False;scores={}
        if path.exists():
            for original in read_tsv(path):
                key=original['raw_file'],original['native_scan'],original['charge'],original['peptide_sequence']
                r=byraw.get(key)
                if not r:continue
                try:scores[r['psm_id']]=float(original['hyperscore'])
                except (ValueError,KeyError):pass
else:xml=True
for _,e in (E.iterparse(str(path),events=('end',),tag='{*}spectrum_query') if xml else []):
    for h in e.findall('.//{*}search_hit'):
        key=e.get('start_scan'),e.get('assumed_charge'),h.get('peptide')
        r=bykey.get(key)
        if not r:continue
        try:mods,n=source_mods(r['peptide_sequence'],h)
        except ValueError:continue
        sig=lambda mm:sorted((m['position'],m['name']) for m in mm)
        if n!=1 or sig(mods)!=sig(json.loads(r['other_modifications'])):continue
        if mode==3:
            score=h.find('.//{*}search_score[@name="hyperscore"]')
            value=float(score.get('value')) if score is not None else None
        else:
            score=h.find('.//{*}interprophet_result')
            if score is None:score=h.find('.//{*}peptideprophet_result')
            value=float(score.get('probability')) if score is not None else None
        if value is not None:scores[r['psm_id']]=max(value,scores.get(r['psm_id'],value))
    e.clear()
selected=[r for r in rows if r['psm_id'] in scores]
assert selected,'No actual source confidence; no imputation permitted'
spectra=a.output_root/'spectra';spectra.mkdir(exist_ok=True)
assets=pd.read_csv(a.input_root/'common/run_assets.tsv',sep='\t');inputs=[]
for run,g in pd.DataFrame(selected).groupby('run_id'):
    write_holdout_mgf(g,assets,spectra/(run+'.mgf'))
for r in selected:
    seq=r['peptide_sequence'];site=int(r['candidate_sites'].split(';')[0])
    modifications=[f'{site-1}={std_aa_mass[seq[site-1]]+79.966331:.6f}']
    for m in json.loads(r['other_modifications']):modifications.append(f"{int(m['position'])-1}={std_aa_mass[m['residue']]+float(m['mass_delta']):.6f}")
    inputs.append([r['run_id']+'.mgf',r['native_scan'],r['charge'],str(scores[r['psm_id']]),seq,','.join(modifications)])
(a.output_root/'input.tsv').write_text(''.join('\t'.join(r)+'\n' for r in inputs))
template=(ROOT/f'results/three_methods_reproduction/LuciPHOr2/{a.dataset}/full/luciphor2.cfg').read_text()
values=dict(SPECTRUM_PATH=str(spectra),INPUT_DATA=str(a.output_root/'input.tsv'),OUTPUT_FILE=str(a.output_root/'native_results.tsv'),
    SELECTION_METHOD=str(mode),MODELING_SCORE_THRESHOLD=str(threshold),NUM_THREADS='4',WRITE_MATCHED_PEAKS_FILE='1',
    MAX_CHARGE_STATE=str(max(int(r['charge']) for r in selected)),MIN_NUM_PSMS_MODEL='50')
for key,value in values.items():template=re.sub(r'^'+key+r'\s*=.*$',key+' = '+value,template,flags=re.M)
template=re.sub(r'^FIXED_MOD\s*=.*$','',template,flags=re.M)
template+='\nVAR_MOD = C 57.021464\nVAR_MOD = K 8.014199\nVAR_MOD = R 10.008269\n'
cfg=a.output_root/'luciphor2.cfg';cfg.write_text(template)
command=['docker','run','--rm','--cpus=4','-u',f'{os.getuid()}:{os.getgid()}','-v',str(ROOT)+':/work','-v',str(ROOT)+':'+str(ROOT),
    '-w',str(a.output_root),'eclipse-temurin:8-jre','java','-Xmx8g','-jar','/work/tools/luciphor2/luciphor2_1.jar',str(cfg)]
with (a.output_root/'run.log').open('w') as f:subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
native=read_tsv(a.output_root/'native_results.tsv');lookup={f"{r['run_id']}.{r['native_scan']}.{r['native_scan']}.{r['charge']}":r for r in selected}
summary=[]
for n in native:
    r=lookup[n['specId']]
    first=';'.join(str(i) for i,c in enumerate(n['predictedPep1'],1) if c in 'sty')
    second=';'.join(str(i) for i,c in enumerate(n['predictedPep2'],1) if c in 'sty')
    top=sorted({first,second}) if float(n['deltaScore'])==0 else [first]
    summary.append(dict(n,psm_id=r['psm_id'],spectrum_id=r['spectrum_id'],predicted_sites=top[0],top_isoform_sets='|'.join(top),
        tie_count=len(top),tie_set_complete=float(n['deltaScore'])!=0 or int(r['candidate_count'])==2,
        status='success' if len(top)==1 else 'ambiguous',raw_score=n['deltaScore'],candidate_count=r['candidate_count']))
save(a.output_root/'localization_summary.tsv',summary)
save(a.output_root/'source_confidence.tsv',[dict(psm_id=r['psm_id'],source=str(path),score=scores[r['psm_id']],selection_method=mode) for r in selected])
js(a.output_root/'completed.json',dict(dataset=a.dataset,input_psms=len(rows),source_confidence_psms=len(selected),processed_psms=len(summary),
    input_sha256=digest(a.input_root/'benchmark_psm.tsv'),confidence_source=str(path),confidence_imputed=False,
    full_candidate_scores_available=False,native_matched_peak_export_requested=True,weights_or_scoring_formula_modified=False))
print(a.dataset,len(summary),'LuciPHOr2 completed',flush=True)
