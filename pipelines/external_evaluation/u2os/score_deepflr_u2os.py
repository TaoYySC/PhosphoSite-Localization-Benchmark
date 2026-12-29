"""Original-only biological feasibility check. No labels or fitted calibration."""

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
from pipelines.external_evaluation.u2os import NATIVE

import ast,numpy as np,pandas as pd
from pathlib import Path
from functools import lru_cache
src=ast.parse((NATIVE/'runtime/firstdropandcombine.py').read_text())
mass=next(ast.literal_eval(n) for n in ast.walk(src) if isinstance(n,ast.Dict) and len(n.keys)>24)
loss=np.array([0.,17.026549,18.010565,97.976897,115.003446,115.987462])
@lru_cache(12000)
def fragment(idx):
    seq,site,ox=keys[idx];mods=set(int(j) for j in ox.split(';') if j)
    atoms=[[mass[aa]]+([mass['Phos']] if i==site else [mass['Ox']] if i in mods else [mass['Car']] if aa=='C' else []) for i,aa in enumerate(seq,1)]
    v=pred[idx,:(len(seq)-1)*36];fi=np.exp2(v.astype(float))-1
    ir=np.flatnonzero(fi>=.0001);i,j=divmod(ir,36);y=(j%12)>=6;z=1+(j%6)//3
    mask=(j<12)|((j<24)&((i+1>=site)!=y));i,j,y,z,ir=[u[mask] for u in [i,j,y,z,ir]]
    b=np.array([sum(a for pair in atoms[:k] for a in pair) for k in range(1,len(seq))]);s=np.array([sum(a for pair in atoms[k:] for a in pair) for k in range(1,len(seq))]);mz=(np.where(y,s[i],b[i])+z*mass['proton']+y*mass['H20']-loss[j%3+3*(j//12)])/z
    import io
    mz=pd.read_csv(io.StringIO("m\n"+"\n".join(map(str,mz)))).m.values
    return mz,fi[ir]

def compete(ids,x,y):
    chunks=[fragment(j) for j in ids];m,inv=np.unique(np.concatenate([c[0] for c in chunks]),return_inverse=True);inv=inv.ravel()
    a=np.searchsorted(x,m).clip(0,len(x)-1);b=(a-1).clip(0);i=np.where(abs(x[b]-m)<=abs(x[a]-m),b,a);i=np.searchsorted(x,x[i]);obs=np.sqrt(np.where(abs(x[i]-m)<m*25e-6,y[i]/max(y),0).astype('f'))
    model=np.zeros((len(ids),len(m)),dtype='f');k=0
    for j,(_,v) in enumerate(chunks):model[j,inv[k:k+len(v)]]=v;k+=len(v)
    model=np.sqrt(model);return np.round((model@obs/np.maximum(np.linalg.norm(model,axis=1)*np.linalg.norm(obs),1e-8)).astype(float),4)

base=DATA / 'results/PXD023665/nine_tools';p=pd.read_table(base/'inference/benchmark_psm.tsv');pids=dict(zip(zip(p.run_id,p.native_scan),p.psm_id))
a=pd.read_table(NATIVE/'bio_prediction_index.tsv.gz',dtype={'oxidation':str},keep_default_na=False);keys=list(a[['sequence','site','oxidation']].itertuples(index=False,name=None));pred=np.load(NATIVE/'bio_predictions.npy',mmap_mode='r');assert (pred.max(axis=1)>0).all()
c=pd.read_table(NATIVE/'bio_candidates.tsv.gz');groups=c.groupby('psm_id',sort=False).indices;predid=c.prediction_id.values;result=np.full(len(c),np.nan)
for line in (base/'06_phossight/components/all_observed.mgf').open():
    if line.startswith('TITLE='):
        name,scan,_,_=line.strip()[6:].rsplit('.',3);pid=pids[name,int(scan)];peaks=[]
    elif line.startswith('END IONS'):
        ix=groups[pid];x,y=np.array(peaks).T;order=x.argsort(kind='stable');result[ix]=compete(predid[ix],x[order],y[order])
    elif line[0].isdigit():peaks.append(list(map(float,line.split()[:2])))
assert np.isfinite(result).all();c['score']=result;c.to_csv(NATIVE/'bio_scored.tsv.gz',sep='\t',index=False)
source=Path(__file__).with_name('select_native.py').read_text();exec(source[source.index('def select('):source.index('c=pd.read_csv')]);out=[];winners=[]
deep(c.merge(p[['psm_id','peptide_sequence']],on='psm_id',validate='m:1'),'PXD023665','DeepFLR biological feasibility')
pd.DataFrame(out).to_csv(NATIVE/'deepflr_biological_psm_only.tsv',index=False,sep='\t');winners[0].to_csv(NATIVE/'bio_psm_calls.tsv.gz',sep='\t',index=False)
