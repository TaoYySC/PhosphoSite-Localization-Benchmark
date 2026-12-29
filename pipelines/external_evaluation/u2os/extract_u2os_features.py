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
from pipelines.external_evaluation.u2os import PLAN_B

from pathlib import Path
import pandas as pd,numpy as np,json,sys,ctypes as ct,multiprocessing as mp
sys.path.insert(0,str(CODE));from adapters.deepflr.common import RESIDUE_MASS
from pipelines.external_evaluation.u2os.estimate_u2os_flr import H,ST,K,sites
B=DATA / 'figure5_real_dataset_flr/native_recovery';base=DATA / 'results/PXD023665/nine_tools';p=pd.read_table(base/'inference/benchmark_psm.tsv',dtype={'oxidation_sites':str},keep_default_na=False);assert len(p)==79867 and p.n_phospho.eq(1).all() and p.psm_id.is_unique and p.candidate_count.min()>=2
pids=dict(zip(zip(p.run_id,p.native_scan),p.psm_id));assert len(pids)==len(p)
f=ct.CDLL(str(H/'features.so')).compute;v=ct.c_void_p;f.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,v,v,ct.c_int,v,v,v,v,v];f.restype=None
lib=pd.read_parquet(PLAN_B/'keys.parquet');pr=np.load(B/'bio_predictions.npy',mmap_mode='r');aux=np.concatenate([np.load(d/'packed.npy') for d in sorted((PLAN_B/'aux').glob('00?'))]);assert len(lib)==len(aux);assert pd.concat([pd.read_parquet(d/'keys.parquet') for d in sorted((PLAN_B/'aux').glob('00?'))],ignore_index=True)[lib.columns].equals(lib)
c=pd.read_table(B/'bio_candidates.tsv.gz').query('~decoy').merge(lib.reset_index(),on=['prediction_id','site'],validate='m:1',how='left');assert len(c)==324788 and c['index'].notna().all();g=c.groupby(K,sort=False).indices;idx=c['index'].values;ids=c.prediction_id.values;pos=c.site.to_numpy('i');meta={r.psm_id:(r.peptide_sequence,r.charge,r.oxidation_sites,r.candidate_sites) for r in p.itertuples()};assert set(meta)==set(g);names=json.load(open(H/'names.json'));w=json.load(open(H/'weights.json'));W=np.array([[w[k][h] for k in ST[1:]] for h in names]);assert not p.peptide_sequence.str.contains('C').any();ref=p.set_index(K).loc[c[K]];assert np.array_equal(ref.peptide_sequence,c.sequence) and np.array_equal(ref.oxidation_sites,c.oxidation) and np.array_equal(ref.charge,c.charge)
def read():
 for line in (base/'06_phossight/components/all_observed.mgf').open():
  if line.startswith('TITLE='):
   name,scan,_,_=line.strip()[6:].rsplit('.',3);pid=pids[name,int(scan)];peaks=[]
  elif line.startswith('END IONS'):yield pid,np.array(peaks)
  elif line[0].isdigit():peaks.append(list(map(float,line.split()[:2])))
def one(pair):
 pid,spec=pair;s,z,ox,choices=meta[pid];ii=g[pid];j=pos[ii];assert list(j)==list(map(int,choices.split(';')));a=np.array([RESIDUE_MASS[r] for r in s]);
 if ox:a[np.array(ox.split(';'),int)-1]+=15.994915
 x,y=np.ascontiguousarray(spec[np.argsort(spec[:,0],kind='stable')].T,dtype='d');assert y.max()>0 and min(y)>=0 and np.isfinite(spec).all();r=pr[ids[ii]];b=aux[idx[ii]];o=np.zeros((len(ii),88));assert r.dtype==b.dtype==np.float32 and r.shape[1]==1044 and b.shape[1:]==(20,29);f(s.encode(),int(z),len(x),x.ctypes.data,y.ctypes.data,len(ii),j.ctypes.data,a.ctypes.data,r.ctypes.data,b.ctypes.data,o.ctypes.data);t=o[:,:73];return pid,t
out=np.full((len(c),73),np.nan);seen=set()
with mp.Pool(8) as pool:
 for pid,r in pool.imap_unordered(one,read(),chunksize=80):
  assert pid not in seen;seen.add(pid);out[g[pid]]=r
  if len(seen)%10000==0:print(len(seen),flush=True)
assert seen==set(g) and np.isfinite(out).all();D=DATA / 'figure5_real_dataset_flr/native_rule_coverage';D.mkdir(parents=True, exist_ok=True);np.save(D/'u2os_features73.npy',out);c[['psm_id','sequence','site','decoy','prediction_id','oxidation','charge']].to_parquet(D/'u2os_feature_keys.parquet',index=False);print('saved',out.shape)

