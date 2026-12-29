"""Isolated Figure 3B configuration and paired inference."""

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

from pathlib import Path
import os,json,hashlib,pickle,re,itertools
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd
OUT=DATA / "results/manuscript_figures/main/figure3B_theoretical_fragment_ablation"
ROOT=DATA
STEP=OUT.parent/'figure3_step01_reference_fragment_composition'
ADAPT=ROOT/'results/relocalization_v2/e13_orthogonal_matrix/Figure3_Orthogonal_TenDataset/v20261207_e21_adapted'
DS=['PXD000138','PXD031171'];MODELS=['AScorePro','PhosphoRS','PTMProphet','LuciPHOr2','Andromeda'];KEY=['dataset','psm_id'];Q=['G1','G2','G3','G4','Zero theory'];BOOT=2000;SEED=20261210
STAGES=['B0_1_reference_selection','B0_2_scoring_compatibility','B0_3_scoring_comparison','B0_4_frozen_baseline','B2_1_backbone_ladder','B2_2_high_charge','B2_3_phosphate_NL','B2_4_a_ions','B2_5_water_NL','B2_6_ammonia_NL','summary','figures','logs']
for s in STAGES:(OUT/s).mkdir(exist_ok=True)
def write(path,x):
 p=OUT/path;p.parent.mkdir(parents=True,exist_ok=True)
 if isinstance(x,(dict,list)) and p.suffix=='.json':p.write_text(json.dumps(x,indent=2));return
 if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
 if p.suffix=='.parquet':x.to_parquet(p,index=False)
 else:x.to_csv(p,index=False,na_rep='NA')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadmeta():return pd.read_csv(OUT/'B0_1_reference_selection/partitions.csv',dtype={'true_position':str,'candidate_sites':str})
def near(a,b,tol):
 a=np.asarray(a);b=np.sort(np.asarray(b))
 if len(b)==0:return np.zeros(len(a),bool)
 ix=np.searchsorted(b,a);hi=np.clip(ix,0,len(b)-1);lo=np.clip(ix-1,0,len(b)-1)
 return np.minimum(abs(a-b[hi]),abs(a-b[lo]))<=tol
def distinct(a,tol):
 out=[]
 for x in sorted(a):
  if not out or x-out[-1]>tol:out.append(x)
 return np.array(out)
def nearest(mz,q,tol):
 q=np.asarray(q);order=np.argsort(q[:,0]);a=q[order,0];ix=np.searchsorted(a,mz);hi=np.clip(ix,0,len(a)-1);lo=np.clip(ix-1,0,len(a)-1);pick=np.where(abs(a[hi]-mz)<abs(a[lo]-mz),hi,lo)
 return np.where(abs(a[pick]-mz)<=tol,order[pick],-1)
def infer(g,features,balanced=False):
 a=g[features].to_numpy(float);good=np.isfinite(a);w=np.ones(len(g)) if not balanced else 1/g.groupby('peptidoform').peptidoform.transform('size').to_numpy();codes,klabels=pd.factorize(g.leakage_cluster,sort=True);k=len(klabels);agg=np.zeros((k,len(features)*2));np.add.at(agg[:,:len(features)],codes,np.nan_to_num(a)*w[:,None]);np.add.at(agg[:,len(features):],codes,good*w[:,None]);n=len(features)
 def mean(x):return np.divide(x[...,:n],x[...,n:],out=np.full(x[...,:n].shape,np.nan),where=x[...,n:]>0)
 point=mean(agg.sum(0));boot=[];rng=np.random.default_rng(SEED)
 if k>=2:
  for start in range(0,BOOT,64):
   ids=rng.integers(k,size=(min(64,BOOT-start),k));bw=np.array([np.bincount(i,minlength=k) for i in ids]);boot.append(mean(bw@agg))
  boot=np.concatenate(boot)
 rows=[]
 for j,f in enumerate(features):
  v=boot[:,j] if len(boot) else np.array([]);v=v[np.isfinite(v)];lo,hi=np.quantile(v,[.025,.975]) if len(v)>=BOOT*.95 else (np.nan,np.nan)
  rows.append(dict(metric=f,value=point[j],ci_low=lo,ci_high=hi,n_psms=len(g),n_clusters=k,weighting='equal_peptidoform' if balanced else 'PSM_weighted',status='low_cluster_count' if k<5 else 'estimated',valid_bootstraps=len(v)))
 return rows
def decide(scores,truth):
 s={str(k):float(v) for k,v in scores.items()};order=sorted(s,key=lambda k:(-s[k],int(k)));best=s[order[0]];top=[k for k in order if best-s[k]<=1e-10];pred=top[0] if len(top)==1 else '';wrong=max(v for k,v in s.items() if k!=truth)
 return dict(predicted_candidate=pred,state='U' if not pred else 'C' if pred==truth else 'W',correct=pred==truth,top_score=best,score_margin=best-s[order[1]],truth_margin=s[truth]-wrong,truth_rank=1+sum(v>s[truth]+1e-10 for v in s.values()),tie_count=len(top))
