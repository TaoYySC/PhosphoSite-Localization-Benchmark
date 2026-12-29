#!/usr/bin/env python3
"""Rescore verified spectra with native cached MSPs and fixed oxidation guard."""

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

import os
import argparse,csv,json,re,subprocess,time
from pathlib import Path
from collections import defaultdict
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,digest
from pipelines.run_localizers.correct_deepms2_oxidation import corrected_script
from pipelines.run_localizers.audit_deepms2_ties import native_top_candidates,phosphosites,modification_sites
from adapters.phossight.pretrained_workflow import write_holdout_mgf
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
p.add_argument('--regenerate-reference',action='store_true')
a=p.parse_args();out=a.output_root;out.mkdir(parents=True,exist_ok=True)
rows=read_tsv(a.input_root/'benchmark_psm.tsv');selected=[];unsupported=[]
for r in rows:
    mods=json.loads(r['other_modifications'])
    reason='NO_NATIVE_HEAVY_REFERENCE_SUPPORT' if any(m['name'] not in {'Oxidation','Carbamidomethyl'} for m in mods) else 'NATIVE_MATCHER_CHARGE_2_3_ONLY' if int(r['charge']) not in {2,3} else ''
    if reason:unsupported.append(dict(psm_id=r['psm_id'],reason=reason));continue
    # Existing native MSP library uses CAM at every C. No bare-C substitution.
    if {int(m['position']) for m in mods if m['name']=='Carbamidomethyl'}!={i for i,c in enumerate(r['peptide_sequence'],1) if c=='C'}:
        unsupported.append(dict(psm_id=r['psm_id'],reason='NATIVE_REFERENCE_FIXED_C_MISMATCH'));continue
    selected.append(r)
save(out/'unsupported_psms.tsv',unsupported,columns=['psm_id','reason'])
if not selected:
    js(out/'completed.json',dict(input_psms=len(rows),processed_psms=0,status='BLOCKED_NO_NATIVE_SUPPORTED_REFERENCE',truth_retained=True));raise SystemExit(0)
source=ROOT/f'results/three_methods_reproduction/DeepMS2-phospho/{a.dataset}/full/msp'
if a.regenerate_reference:
    (out/'msp').mkdir(exist_ok=True)
else:
    (out/'msp').symlink_to(source.resolve()) if not (out/'msp').exists() else None
spectra=out/'mgf';spectra.mkdir(exist_ok=True)
assets=pd.read_csv(a.input_root/'common/run_assets.tsv',sep='\t')
for run,g in pd.DataFrame(selected).groupby('run_id'):write_holdout_mgf(g,assets,spectra/(run+'.mgf'))
queries=[];mapping={}
for r in selected:
    site=int(r['candidate_sites'].split(';')[0]);ox=set(int(s) for s in r['oxidation_sites'].split(';') if s)
    seq=''.join(c+('*' if i==site else '')+('@' if i in ox else '') for i,c in enumerate(r['peptide_sequence'],1))
    queries.append(dict(file=r['run_id'],scan=r['native_scan'],charge=r['charge'],peptide=seq))
    mapping[f"{r['run_id']}.{r['native_scan']}.{r['native_scan']}"]=r
with (out/'input.psm.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(queries[0]));w.writeheader();w.writerows(queries)
if a.regenerate_reference:
    import sys
    sys.path.insert(0,str(CODE/'adapters/deepms2'))
    from adapters.deepms2.run_deepms2 import run_parallel_msp,MODELS,PREDICT
    driver_path=CODE/'adapters/deepms2/run_deepms2_official.R'
    rscript=os.environ.get("RSCRIPT", "Rscript")
    phases=[]
    with (out/'reference_generation.log').open('w') as log:
        def invoke(name,command):
            start=time.monotonic()
            subprocess.run(list(map(str,command)),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            phases.append(dict(phase=name,wall_seconds=time.monotonic()-start,command=list(map(str,command))))
        invoke('native_candidate_enumeration',[rscript,driver_path,ROOT/'tools/DeepMS2-phospho',out,'generate'])
        files=sorted(out.glob('*phospho1.peptide.csv'))
        assert len(files)==3
        nonempty=[]
        for path in files:
            count=sum(1 for _ in path.open())-1
            if count>0:nonempty.append(path)
            else:
                for charge in (2,3):(out/'msp'/f'{path.stem}_charge{charge}.prediction.ions.json').write_text('{}\n')
        for charge in (2,3):
            outputs=[out/'msp'/f'{path.stem}_charge{charge}.prediction.ions.json' for path in nonempty]
            invoke('native_DeepDIA_prediction_charge'+str(charge),[
                os.environ.get("AUTORT_PYTHON", "python"),PREDICT,'--in',*nonempty,
                '--model',MODELS[charge],'--charge',str(charge),'--out',*outputs])
        start=time.monotonic();run_parallel_msp(out,log)
        phases.append(dict(phase='native_neutral_loss_and_budding_reference_generation',wall_seconds=time.monotonic()-start))
    # Native reader cannot consume empty MSP stubs. They are outputs of this run.
    for path in (out/'msp').glob('*.msp'):
        if path.stat().st_size==0:path.unlink()
    save(out/'reference_generation_phases.csv',phases)
    source=out/'msp'
matcher=out/'spectral_matching_fixed.R'
matcher_text=corrected_script((ROOT/'tools/DeepMS2-phospho/code/scripts/spectral_matching.R').read_text())
# Native example titles contain metadata after the charge. Our source-linked
# titles may end at the charge; both must normalize to the same run.scan.scan.
old_title=r"sub('^(.*\\.[0-9]+\\.[0-9]+)\\.[0-9]* .*', '\\1', x$title)"
new_title=r"sub('^(.*\\.[0-9]+\\.[0-9]+)\\.[0-9]+( .*)?$', '\\1', x$title)"
if matcher_text.count(old_title)!=1:raise ValueError('Unexpected native spectrum-title parser')
matcher_text=matcher_text.replace(old_title,new_title)
# The native script changes into referencePath before entering spectraPath.
# Absolute paths keep fresh reference directories independent of cache layout.
for variable,path in [('referencePath',out/'msp'),('spectraPath',spectra)]:
    matcher_text,count=re.subn(r'^'+variable+r' = .*$',lambda _:variable+' = '+json.dumps(str(path.resolve())),matcher_text,flags=re.MULTILINE)
    if count!=1:raise ValueError('Unexpected native matcher path declaration: '+variable)
matcher.write_text(matcher_text)
pkgs=os.environ.get("CONDA_PKGS_DIRS", "pkgs")
driver=out/'run.R';driver.write_text(f".libPaths(c(Sys.glob('{pkgs}/r-*r45*/lib/R/library'),.libPaths()))\nsource('{ROOT}/tools/DeepMS2-phospho/code/init.R')\nsetwd('{out}')\nsource('{matcher}')\n")
with (out/'run.log').open('w') as f:subprocess.run([os.environ.get("RSCRIPT", "Rscript"),str(driver)],stdout=f,stderr=subprocess.STDOUT,check=True)
groups=defaultdict(list)
with (out/'spectral_matching.result.csv').open() as f:
    for r in csv.DictReader(f):groups[r['spectrum']].append(r)
if not groups:raise RuntimeError('Native matcher returned no spectra for supported input; see run.log')
summary=[];candidates=[]
for title,g in groups.items():
    psm=mapping[title];top=native_top_candidates(g);tops=sorted(set(phosphosites(r['peptide']) for r in top))
    complete={phosphosites(r['peptide']) for r in g}=={(int(s),) for s in psm['candidate_sites'].split(';')}
    summary.append(dict(psm_id=psm['psm_id'],spectrum_id=psm['spectrum_id'],top_isoform_sets='|'.join(';'.join(map(str,v)) for v in tops),
        predicted_sites=';'.join(map(str,tops[0])),tie_count=len(tops),status='success' if len(tops)==1 else 'ambiguous',
        raw_score=g[0]['deltaScore'],candidate_set_complete=complete))
    for r in g:candidates.append(dict(psm_id=psm['psm_id'],spectrum_id=psm['spectrum_id'],candidate_sites=';'.join(map(str,phosphosites(r['peptide']))),
        raw_score=r['score'],candidate_rank=r['rank'],native_delta=r['deltaScore'],modified_peptide=r['peptide']))
save(out/'localization_summary.tsv',summary);save(out/'candidate_scores.tsv',candidates)
js(out/'completed.json',dict(dataset=a.dataset,input_psms=len(rows),supported_psms=len(selected),processed_psms=len(summary),
    source_msp=str(source),source_reference_status='fresh native prediction, neutral loss and budding' if a.regenerate_reference else 'native previously generated intensities/loss/budding; reference cache warm',
    input_sha256=digest(a.input_root/'benchmark_psm.tsv'),spectrum_source='frozen verified spectrum assets',
    score_formula_changed=False,fixed_oxidation_guard=True,reference_generation_rerun=a.regenerate_reference,
    timing_scope='full native prediction/reference generation and spectral matching' if a.regenerate_reference else 'native spectral matching only; not end-to-end model/reference generation'))
print(a.dataset,len(summary),'DeepMS2-phospho rescored',flush=True)
