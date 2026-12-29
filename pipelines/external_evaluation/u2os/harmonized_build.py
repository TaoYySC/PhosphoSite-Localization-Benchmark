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
from pipelines.external_evaluation.u2os import REPLAY

import os
from pathlib import Path
os.chdir(REPLAY)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
s=(REPLAY/'replay.py').read_text().split('def process')[0].replace('./features.so',str(REPLAY/'harmonized/features.so')).replace("source=lib.source.values", "H=REPLAY/'harmonized';n0=len(lib);lib=pd.concat([lib,pd.read_parquet(H/'additional.parquet')],ignore_index=True);source=lib.source.values").replace('idx=c.idx.values', '''train=pd.read_parquet(H/'train.parquet');c=pd.concat([c,train],ignore_index=True);idx=c.idx.values''').replace('ax=np.stack([aux[j//25000][j%25000] for j in ix])','ax=np.stack([aux[j//25000][j%25000] if j<n0 else extra[(j-n0)//25000][(j-n0)%25000] for j in ix])')
exec(s)
assert 'complete' in (H/'train.log').read_text()
extra=[np.load(d/'packed.npy',mmap_mode='r') for d in sorted((H/'aux').glob('00?'))]
for pid,(spec,peptide,z) in pickle.load(open(REPLAY/'queries.pkl','rb')).items():
 if pid in groups and pid not in q:
  j=idx[groups[pid][0]];assert seq[j]==peptide and charge[j]==z;q[pid]=spec
assert len(groups)==len(q)==72154
assert np.array_equal(seq[idx],c.sequence) and np.array_equal(sites[idx],c.site) and np.array_equal(ox[idx],c.oxidation) and np.array_equal(charge[idx],c.charge)
assert c.groupby(K).charge.nunique().max()==1
for h,d in enumerate(sorted((REPLAY/'aux').glob('[0-9]*'))):
 keys=['sequence','site','oxidation','charge'];assert pd.read_parquet(d/'keys.parquet')[keys].reset_index(drop=True).equals(lib.iloc[25000*h:min(n0,25000*(h+1))][keys].reset_index(drop=True))
def process(pid):
 ii=groups[pid];tg=ii[~decoy[ii]];dc=ii[decoy[ii]];spec=q[pid];x,y=np.ascontiguousarray(spec[np.argsort(spec[:,0],kind='stable')].T,dtype='d');f=features(idx[tg[0]],x,y);assert np.array_equal(idx[tg],lookup[idx[tg[0]]]);r=np.empty((len(ii),2,73));r[:len(tg),0]=f;r[:len(tg),1]=f.mean(0)
 for j,h in enumerate(dc,len(tg)):
  i=idx[h];v=features(i,x,y);r[j,0]=v[np.searchsorted(sites[lookup[i]],sites[i])];r[j,1]=v.mean(0)
 assert np.array_equal(ii,np.r_[tg,dc]);return r
out=np.lib.format.open_memmap(H/'features.npy',mode='w+',dtype='float64',shape=(len(c),2,73))
with mp.Pool(12) as pool:
 for j,(pid,r) in enumerate(zip(groups,pool.imap(process,groups,chunksize=60))):
  if j%10000==0:print(j,flush=True)
  out[groups[pid]]=r
out.flush();assert np.isfinite(out).all();(H/'names.json').write_text(json.dumps(names));print('complete')
