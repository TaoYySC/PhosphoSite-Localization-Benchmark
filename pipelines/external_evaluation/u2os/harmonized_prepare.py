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

import pandas as pd,numpy as np
from pathlib import Path
H=REPLAY/'harmonized';K='psm_id';C=['sequence','site','oxidation','charge'];out=H/'aux';H.mkdir(parents=True, exist_ok=True);out.mkdir(exist_ok=True)
s=pd.read_parquet(REPLAY/'scope.parquet');t=s[s.fold>0];v=s[s.keep];assert not set(t.family)&set(v.family) and not set(t.peptide_sequence)&set(v.peptide_sequence)
s['role']=np.select([s.fold>0,s.keep],['train','replay'],'family_excluded');s[[K,'dataset','role','family','fold']].to_parquet(H/'split.parquet');print(s.groupby(['dataset','role']).size())
a=t.merge(pd.read_parquet(str(DATA / 'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet'),columns=[K,'candidate_sites','oxidation_sites','charge'],filters=[('dataset','in',list(t.dataset.unique()))]),on=K,validate='1:1').rename(columns={'peptide_sequence':'sequence','oxidation_sites':'oxidation'});a['site']=a.candidate_sites.str.split(';');a=a.explode('site');a.site=a.site.astype(int);lib=pd.read_parquet(REPLAY/'plain.parquet');x=a[C].drop_duplicates().merge(lib,how='left',on=C);x=x[x.source.isna()][C].reset_index(drop=True);print(len(a),len(x));x.to_csv(H/'train_missing.tsv.gz',sep='\t',index=False);x['source']='harmonized/train';x['prediction_id']=x.index;x.to_parquet(H/'additional.parquet');z=a[[K]+C].merge(pd.concat([lib,x],ignore_index=True).reset_index(names='idx')[C+['idx']],validate='m:1',on=C,how='left');assert z.idx.notna().all();z.assign(decoy=False).to_parquet(H/'train.parquet',index=False)
for i in range(0,len(x),25000):
 z=x.iloc[i:i+25000].copy();d=out/str(i//25000).zfill(3);d.mkdir(exist_ok=True);m=[];p=[]
 for s,j,ox,c in z[C].itertuples(index=False,name=None):
  mods={int(k):'Oxidation' for k in ox.split(';') if k};mods[j]='Phospho';m.append(';'.join(f'{s[k-1]}{k}({mods[k]})' for k in sorted(mods)));p.append(';'.join(f'{k},{mods[k]}[{s[k-1]}]' for k in sorted(mods)))
 z['modification']=m;z['modinfo']=p;z[['sequence','modinfo','charge']].rename(columns={'sequence':'peptide'}).to_csv(d/'p.tsv',sep='\t',index=False);z.to_parquet(d/'keys.parquet');
 for c in [2,3]:
  sub=z.loc[z.charge==c,['sequence','modification']];
  if len(sub):sub.to_csv(d/f'm{c}.csv',index=False)
 cfg=DATA / 'results/PXD023665/nine_tools/06_phossight/components/pdeep3_zero_shot.cfg'.read_text();(d/'p.cfg').write_text('\n'.join('predict_input = '+str((d/'p.tsv').resolve()) if l.startswith('predict_input') else l for l in cfg.splitlines())+'\n')
