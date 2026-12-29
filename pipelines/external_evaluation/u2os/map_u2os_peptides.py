"""Audit coordinate collisions without selecting or reporting protein-site yield."""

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

import numpy as np,pandas as pd
from pathlib import Path
base=DATA / 'results/PXD023665/nine_tools'
p=pd.read_table(NATIVE/'coordinate_audit.tsv.gz');p=p[p.mapped].copy();a=pd.read_table(NATIVE/'luci/PXD023665/all_scores.debug',keep_default_na=False).merge(pd.read_table(base/'LuciPHOr2/PXD023665/full/psm_map.tsv')[['specId','psm_id']],validate='m:1').merge(p,left_on='psm_id',right_on='benchmark_psm_id',validate='m:1')
def pos(s):
    z=[i for i,c in enumerate(s) if c in 'sty' or not c.isalpha()];assert len(z)==1,s
    return z[0]
a['offset']=a.curPermutation.map(pos);a['position']=a['Start position'].astype(int)+a.offset;a['residue']=[s[i] for s,i in zip(a.Sequence,a.offset)]
assert (a.residue.isin(list('STY'))==a.isDecoy.eq(0)).all()
k=['Proteins','position'];assert a.groupby(k).residue.nunique().max()==1
s=a.groupby(k+['residue','isDecoy'],as_index=False).agg(candidate_psms=('psm_id','nunique'),sequences=('Sequence','nunique'),best_score=('score','max'))
s.to_csv(NATIVE/'mapped_luci_opportunities.tsv.gz',sep='\t',index=False)
print(s.groupby('isDecoy').agg(opportunities=('position','size'),rows=('candidate_psms','sum'),multi_peptide=('sequences',lambda x:(x>1).sum())))
x=pd.read_table(NATIVE/'bio_scored.tsv.gz');print(x.groupby('decoy').score.describe());print('PSMs without swaps',79867-x[x.decoy].psm_id.nunique());print('duplicate swap sites',x[x.decoy].duplicated(['psm_id','site']).sum());print(pd.read_table(NATIVE/'bio_psm_calls.tsv.gz').rank_score.eq(0).sum())
