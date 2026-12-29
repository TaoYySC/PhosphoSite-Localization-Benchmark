"""Test a single preselected opportunity correction on additional datasets."""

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

import pandas as pd,numpy as np,hashlib,re
from pathlib import Path
source=Path(__file__).with_name('select_native.py').read_text();exec(source[source.index('def select('):source.index('c=pd.read_csv')]);out=[];winners=[]
meta=pd.read_parquet(str(DATA / 'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet'),columns=['psm_id','dataset','peptide_sequence'])
for ds in ['PXD008707','PXD000759','PXD028601','PXD007058','PXD013210','PXD014525']:
    folder=NATIVE/'luci'/ds
    p=pd.read_table(DATA / 'results/three_methods_reproduction/LuciPHOr2'/ds/'full/psm_map.tsv').merge(meta[meta.dataset==ds],on='psm_id',validate='1:1')
    w=pd.read_table(folder/'winners.tsv').merge(p,on='specId',validate='1:1')
    print(ds,len(p),len(w),len(meta[meta.dataset==ds]));assert len(w)==len(p)==len(meta[meta.dataset==ds])
    def pos(s):
        a=[i for i,c in enumerate(s,1) if c in 'sty' or not c.isalpha()];assert len(a)==1,s
        return a[0]
    w['site']=w.predictedPep1.map(pos);w['decoy']=w.isDecoy1.astype(bool);w['rank_score']=w.deltaScore
    a=pd.read_table(folder/'all_scores.debug',keep_default_na=False).merge(p,on='specId',validate='m:1');a['site']=a.curPermutation.map(pos)
    assert all((s[i-1] not in 'STY')==bool(d) for s,i,d in zip(a.peptide_sequence,a.site,a.isDecoy))
    a=a.drop_duplicates(['peptide_sequence','site']);u=w[w.rank_score.gt(0)].sort_values('rank_score',ascending=False).drop_duplicates(['peptide_sequence','site'])
    select(u,ds,'LuciPHOr2',len(a)/a.isDecoy.sum(),'peptide-site exploratory')
    if ds in ['PXD008707','PXD000759','PXD028601']:select(w,ds,'LuciPHOr2')
pd.DataFrame(out).to_csv(NATIVE/'luci_extra_thresholds.tsv',sep='\t',index=False);pd.concat(winners).to_parquet(NATIVE/'luci_extra_calls.parquet',index=False)
(NATIVE/'luci_extra.sha256').write_text(''.join(hashlib.sha256((NATIVE/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['luci_extra_calls.parquet','luci_extra_thresholds.tsv']))
