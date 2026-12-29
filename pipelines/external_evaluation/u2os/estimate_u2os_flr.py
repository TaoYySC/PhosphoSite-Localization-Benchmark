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

import pandas as pd,numpy as np,hashlib
from pathlib import Path
from sklearn.mixture import GaussianMixture
H=DATA / 'figure5_plan_a/deep_replay/harmonized';K='psm_id';ST=['Original','T','P','TP'];L=[.005,.01,.02,.05,.1]
def sites(c,k):
 a=c[[K,'sequence','site',k]].sort_values([K,k],ascending=[True,False]);g=a.groupby(K,sort=False);r=g.cumcount();assert r.max()>=1 and sum(r==1)==a[K].nunique();a['margin']=(a[k]-np.where(r==0,a[K].map(a[r==1].set_index(K)[k]),g[k].transform('max'))).round(12);z=a.groupby(['sequence','site']).margin.agg(['max','size']).reset_index().rename(columns={'max':'margin','size':'support'});return z

def fit(z,ds,k,mode):
 z=z.copy();z['pep']=np.nan;z['stratum']=np.digitize(z.support,[2,5,16]);z['dataset']=ds;z['strategy']=k;z['mode']=mode
 for b,a in z.groupby('stratum'):
  x=a.margin.values;scale=np.median(abs(x[x!=0])) if np.any(x!=0) else 0;info=dict(dataset=ds,strategy=k,mode=mode,stratum=b,sites=len(a),scale=scale,usable=False)
  if len(x)>=100 and scale>0:
   v=x/scale;v=(np.arcsinh(v) if mode=='asinh' else v).reshape(-1,1);m,t=[GaussianMixture(n_components=j,covariance_type='tied',n_init=5,random_state=101,max_iter=500,tol=1e-7).fit(v) for j in (1,2)];lo=t.means_.argmin();gain=m.bic(v)-t.bic(v);ok=t.converged_ and gain>0 and min(t.weights_)>=.01;info.update(usable=ok,bic_gain=gain,weight_low=t.weights_[lo],mu_low=t.means_.min(),mu_high=t.means_.max(),sd=np.sqrt(t.covariances_[0,0]),converged=t.converged_)
   if ok:z.loc[a.index,'pep']=t.predict_proba(v)[:,lo].round(12)
  models.append(info)
 a=z[(z.margin>0)&z.pep.notna()];g=a.groupby('pep').size();n=g.cumsum();est=(g*g.index.to_numpy()).cumsum()/n
 for level in L:
  ok=est[est<=level];cut=ok.index[-1] if len(ok) else np.nan;thresholds.append([ds,k,mode,level,cut,int(n[cut]) if len(ok) else 0,ok.iloc[-1] if len(ok) else np.nan,len(a),z.pep.isna().sum()])
 return z
if __name__=='__main__':
 models=[];thresholds=[];rows=[];c=pd.read_parquet(H.parent/'all_candidates.parquet');x=pd.read_parquet(H/'scored.parquet');assert x[[K,'idx','site','decoy']].equals(c[[K,'idx','site','decoy']]);c=c[~c.decoy].copy();c[ST]=x.loc[c.index,['Original','pool_common_T','pool_common_P','pool_common_TP']].values;assert c[K].nunique()==62271 and not c.duplicated([K,'site']).any()
 for ds,p in c.groupby(c[K].str.split(':').str[0]):
  for k in ST:
   a=sites(p,k);print(ds,k,len(a),flush=True)
   for mode in ['asinh','linear']:rows.append(fit(a,ds,k,mode))
 pd.concat(rows).to_parquet(PLAN_B/'locked.parquet',index=False);pd.DataFrame(models).to_csv(PLAN_B/'models.tsv',sep='\t',index=False,na_rep='NA');pd.DataFrame(thresholds,columns='dataset strategy mode level cutoff accepted estimated eligible unsupported'.split()).to_csv(PLAN_B/'thresholds.tsv',sep='\t',index=False,na_rep='NA');(PLAN_B/'lock.sha256').write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+str(f)+'\n' for f in [PLAN_B/'protocol.md',Path(__file__),PLAN_B/'models.tsv',PLAN_B/'thresholds.tsv',PLAN_B/'locked.parquet',H/'scored.parquet',H/'weights.json',H/'split.parquet',H.parent/'all_candidates.parquet']))
