"""Shared definitions; all writes are confined to this reconstruction."""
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
import json,hashlib,sys,io
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
CODE=Path(__file__).resolve().parents[2]
ROOT=DATA
OUT=ROOT/'results/manuscript_figures/main/Figure2_SpectralEvidence/reconstruction_20261204_103457'
OLD=ROOT/'results/manuscript_figures/main/Figure2_SpectralEvidence/ten_dataset_v2'
F1=ROOT/'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2'
AUDIT=ROOT/'results/manuscript_figures/main/Figure2_SpectralEvidence/extended_data_audit_20261204_101520'
METHODS=['PhosphoRS','AScorePro','PTMProphet','LuciPHOr2','DeepFLR','DeepMS2-phospho','PhosSight','DeepRescore2','MaxQuant']
DATASETS=['PXD000138','PXD031171','PXD006722','PXD004573','PXD000759','PXD007058','PXD008707','PXD013210','PXD014525','PXD028601']
CLASSES=['Full consensus','Dominant consensus','Partial disagreement','Strong disagreement']
COLORS=['#4C78A8','#72B7B2','#E3B23C','#C84045']
REGIMES=['NZ / zero SDI','NZ / low SDI','NZ / higher SDI','Weak / low SDI','Weak / higher SDI','Clear','Strong']
KEY=['dataset','psm_id'];RNG=np.random.default_rng(20261204)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'normal','xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
FIGURES=[]
def save_table(name,d,folder='summaries'):
 p=OUT/folder/name;p.parent.mkdir(parents=True,exist_ok=True)
 if not isinstance(d,pd.DataFrame):d=pd.DataFrame(d)
 if p.exists():
  if p.suffix=='.parquet':
   pd.testing.assert_frame_equal(pd.read_parquet(p),d.reset_index(drop=True),check_dtype=False);return d
  candidate=d.to_csv(index=False,na_rep='NA')
  if p.read_text()==candidate:return d
  pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(io.StringIO(candidate)),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-14)
  return d
 if p.suffix=='.parquet':d.to_parquet(p,index=False)
 else:d.to_csv(p,index=False,na_rep='NA')
 return d

def save_json(name,v,folder='configs'):
 p=OUT/folder/name
 if p.exists():
  if json.loads(p.read_text())==json.loads(json.dumps(v,default=str)):return
  raise FileExistsError(p)
 with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,default=str)

def save_fig(fig,name):
 fig.tight_layout(pad=.7)
 # Font sizes refer to the exported physical size. Standalone pages <=180mm wide.
 for text in fig.findobj(matplotlib.text.Text):
  if text.get_text():
   if text.get_fontsize()<8:text.set_fontsize(8)
   text.set_color('black')
 for ext in ['png','svg','pdf']:
  p=OUT/'figures'/(name+'.'+ext)
  if not p.exists():fig.savefig(p,dpi=600)
 FIGURES.append(dict(figure=name,width_inches=fig.get_figwidth(),height_inches=fig.get_figheight(),minimum_font_pt=8,dpi_png=600,a4_placement='Place at native width; do not reduce below native physical size'))
 plt.close(fig)

def heat(ax,m,counts=None,label='Accuracy (%)',diverging=False,limits=None):
 v=m.to_numpy(float)
 if limits is None:limits=(-1,1) if diverging else (0,100)
 im=ax.imshow(np.ma.masked_invalid(v),cmap='RdBu_r' if diverging else 'YlGnBu',vmin=limits[0],vmax=limits[1],aspect='auto')
 ax.set_xticks(range(len(m.columns)),m.columns,rotation=28,ha='right');ax.set_yticks(range(len(m.index)),m.index)
 for i in range(len(m)):
  for j in range(len(m.columns)):
   t=f'{v[i,j]:.1f}' if np.isfinite(v[i,j]) else 'NA'
   if counts is not None and np.isfinite(v[i,j]):t+='\nn='+str(int(counts.iloc[i,j]))
   ax.text(j,i,t,ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.76,pad=.15))
 ax.figure.colorbar(im,ax=ax,label=label,fraction=.035,pad=.02)
 return im

def load():
 q=pd.read_parquet(OLD/'plot_data/psm_evidence_analysis.parquet')
 l=pd.read_parquet(F1/'plot_data/psm_evaluation.parquet')
 l=l[l.common_evaluable&l.method_evaluable].copy()
 l['is_correct']=l.is_correct.astype(bool)
 assert not q.duplicated(KEY).any() and not l.duplicated(KEY+['method']).any()
 q['cluster']=q.dataset+'|'+q.peptide_sequence+'|'+q.charge.astype(str)+'|'+q.other_modifications+'|'+q.candidate_sites
 q['disagreement']=q.max_candidate_votes.le(6)
 return q,l

def bh(p):
 a=np.asarray(p,float);out=np.full(len(a),np.nan);ix=np.flatnonzero(np.isfinite(a));order=ix[np.argsort(a[ix])]
 if len(order):out[order]=np.minimum(1,np.minimum.accumulate((a[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
 return out

def macro_boot(frame,value,group='cluster',repeats=500):
 """Resample whole peptide/chemistry clusters within dataset; macro dataset mean."""
 groups=[]
 for ds,g in frame.dropna(subset=[value]).groupby('dataset'):
  a=g.groupby(group)[value].agg(['sum','count']).to_numpy(float)
  if len(a):groups.append(a)
 if not groups:return np.nan,np.nan,np.nan,0
 stats=[];est=[]
 for a in groups:
  est.append(a[:,0].sum()/a[:,1].sum());w=RNG.integers(0,len(a),size=(repeats,len(a)));s=a[w].sum(axis=1);stats.append(s[:,0]/s[:,1])
 b=np.mean(stats,axis=0)
 return float(np.mean(est)),float(np.quantile(b,.025)),float(np.quantile(b,.975)),len(groups)

def similarity(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.dot(a,b)/den) if den>0 else np.nan

def paired_test(values):
 a=np.asarray(values,float);a=a[np.isfinite(a)]
 return float(wilcoxon(a).pvalue) if len(a)>=3 and np.any(a!=0) else np.nan

def source_hash(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
