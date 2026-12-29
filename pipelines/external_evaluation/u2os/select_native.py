"""Freeze dataset-internal thresholds without reading localization labels."""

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

from pathlib import Path
import pandas as pd,numpy as np,hashlib
R=DATA / 'results'; B=R/'PXD023665/nine_tools'; U=R/'nine_method_benchmark/unified_rerun_v1/runs'
meta=pd.read_table(NATIVE/'inputs.tsv');out=[];coverage=[];winners=[]
def select(w,ds,m,factor=None,unit='PSM'):
    w=w.sort_values('rank_score',ascending=False).copy()
    assert w.rank_score.notna().all() and w.psm_id.is_unique
    w['count']=1
    b=w.groupby('rank_score',sort=False).agg(n=('count','sum'),d=('decoy','sum')).cumsum()
    if factor is not None:
        raw=factor*b.d/b.n
        q=raw.iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    elif m=='PTMProphet':
        raw=q=(1-w.rank_score).cumsum().groupby(w.rank_score,sort=False).last()/b.n
    else:
        raw=q=w.groupby('rank_score',sort=False).globalFLR.max()
    w['dataset']=ds;w['method']=m;w['unit']=unit
    for t in [.005,.01,.02,.05,.1]:
        ok=b[(q>=0)&(q<=t)&(b.n>b.d)]
        cut=ok.index[-1] if len(ok) else np.nan
        accept=w.rank_score>=cut
        w[f'pass_{t}']=accept
        r=dict(dataset=ds,method=m,strategy='Original',unit=unit,target_flr=t,threshold=cut,opportunity_factor=factor,eligible=len(w),status='unsupported' if not len(ok) else 'selected')
        if len(ok):
            r.update(accepted_targets=int((accept&~w.decoy).sum()),accepted_decoys=int((accept&w.decoy).sum()) if m!='PTMProphet' else None,estimated_flr=q.loc[cut],raw_estimate=raw.loc[cut])
        out.append(r)
    winners.append(w[['dataset','method','unit','psm_id','peptide_sequence','site','decoy','rank_score']+[k for k in w if k.startswith('pass_')]])

def deep(c,ds,m):
    assert np.isfinite(c.score).all() and c.groupby('psm_id').decoy.min().eq(False).all()
    c=c.sort_values(['psm_id','score','decoy'],ascending=[True,False,True],kind='stable')
    w=c.drop_duplicates('psm_id').copy()
    targets=c[~c.decoy];by=targets.groupby('psm_id');first=by.score.first();second=targets[by.cumcount()==1].set_index('psm_id').score
    w['rank_score']=w.score-np.where(w.decoy,w.psm_id.map(first),w.psm_id.map(second))
    if m.startswith("DeepFLR") and "adapter" not in m: w["rank_score"]=w.rank_score.round(4)
    select(w,ds,m,len(c)/c.decoy.sum())
    if m=='DeepFLR':
        # Experimental unique candidate opportunities, with swapped backbones retained.
        keys=['peptide_sequence','backbone','site','decoy']
        a=c.drop_duplicates(keys);u=w.sort_values('rank_score',ascending=False).drop_duplicates(keys)
        select(u,ds,m,len(a)/a.decoy.sum(),'peptide-site exploratory')
        coverage.append(dict(dataset=ds,method=m,targets=len(targets),decoys=c.decoy.sum(),psms=len(w),unique_target_opportunities=(~a.decoy).sum(),unique_decoy_opportunities=a.decoy.sum(),zero_delta=w.rank_score.eq(0).sum(),cross_class_top_ties=int((w.psm_id.map(c[c.decoy].groupby('psm_id').score.max())==w.psm_id.map(first)).sum())))

c=pd.read_csv(NATIVE/'scored.csv').merge(meta,on=['SourceFile','Spectrum'],validate='m:1')
c['backbone']=c.key.str.replace('[1234]','',regex=True);c['decoy']=c.backbone!=c.peptide_sequence
c['site']=c.key.str.split('1').str[0].str.replace('[23]','',regex=True).str.len()
assert c.key.str.count('1').eq(1).all() and all(sorted(a)==sorted(b) and a[i-1] in 'STY' for a,b,i in zip(c.backbone,c.peptide_sequence,c.site))
assert len(c)==16463 and c.psm_id.nunique()==len(meta)
for ds,g in c.groupby('dataset'): deep(g,ds,'DeepFLR')
base=R/'PXD000138';p=pd.read_table(base/'dl_benchmark_v1/benchmark_psm.tsv',usecols=['spectrum_id','psm_id','peptide_sequence'])
t=pd.read_table(base/'pretrained_localization_benchmark_v1/deepflr/evaluation_holdout/candidate_scores.tsv',usecols=['spectrum_id','candidate_sites','raw_score']).assign(decoy=False)
d=pd.read_table(base/'paper_native_benchmark_v1/deepflr/pretrained_zero_shot/holdout/decoy_candidate_scores.tsv',usecols=['spectrum_id','candidate_sites','raw_score']).assign(decoy=True)
deep(pd.concat([t,d]).merge(p,on='spectrum_id',validate='m:1').rename(columns={'candidate_sites':'site','raw_score':'score'}),'PXD000138','DeepFLR archived adapter')
for ds in list(meta.dataset.unique())+['PXD023665']:
    bio=ds=='PXD023665';folder=NATIVE/'luci'/ds
    inp=B/'LuciPHOr2'/ds/'full' if bio else R/'three_methods_reproduction/LuciPHOr2'/ds/'full'
    p=pd.read_table(B/'inference/benchmark_psm.tsv') if bio else meta[meta.dataset==ds]
    a=pd.read_table(folder/'all_scores.debug',keep_default_na=False)
    w=pd.read_table(folder/'winners.tsv').merge(pd.read_table(inp/'psm_map.tsv')[['specId','psm_id']],validate='1:1')
    n=a.groupby(['specId','isDecoy']).size().unstack(fill_value=0).reindex(w.specId)
    assert np.isfinite(a.score).all() and not a.duplicated(['specId','curPermutation']).any()
    coverage.append(dict(dataset=ds,method='LuciPHOr2',targets=n[0].sum(),decoys=n[1].sum(),psms=len(w),target_count_match=int((n[0].values==w.numPPS).sum()),both_classes=int((n.min(axis=1)>0).sum()),zero_delta=w.deltaScore.eq(0).sum()))
    w=w.merge(p[['psm_id','peptide_sequence']],on='psm_id',validate='1:1');assert len(w)==len(p)
    w['site']=w.predictedPep1.str.find('s')
    w['site']=[next((i for i,x in enumerate(s,1) if x in 'sty'),0) for s in w.predictedPep1]
    w['decoy']=w.isDecoy1.astype(bool);assert w.loc[~w.decoy,'site'].gt(0).all()
    select(w.assign(rank_score=w.deltaScore),ds,'LuciPHOr2')
    paths=[B/'03_ptmprophet/localization_summary.tsv'] if bio else list((U/ds/'PTMProphet/repeat_1/native/PTMProphet').glob('*/benchmark/localization_summary.tsv'))
    x=pd.concat([pd.read_table(path,dtype={'top_isoform_sets':str}) for path in paths]).merge(p[['spectrum_id','psm_id']],on='spectrum_id',validate='1:1')
    x=x[x.top_tie_count.eq(1)&x.status.eq('success')].copy()
    select(x.assign(rank_score=x.top_probability,site=x.top_isoform_sets.astype(int),decoy=False),ds,'PTMProphet')
for name,table in [('native_thresholds',pd.DataFrame(out)),('candidate_coverage',pd.DataFrame(coverage))]:table.to_csv(NATIVE/(name+'.tsv'),sep='\t',index=False,na_rep='NA')
pd.concat(winners).to_parquet(NATIVE/'locked_calls.parquet',index=False)
(NATIVE/'selection.sha256').write_text(''.join(hashlib.sha256((NATIVE/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['locked_calls.parquet','native_thresholds.tsv','candidate_coverage.tsv']))
