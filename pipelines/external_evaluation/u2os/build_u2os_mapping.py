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

import pandas as pd, zipfile, numpy as np, hashlib
from pathlib import Path
base=DATA / 'results/PXD023665/benchmark_inputs/published_maxquant_candidates/common'
p=pd.read_table(base/'psm_manifest.tsv')
assert len(p)==79867 and p.spectrum_id.is_unique
NATIVE.mkdir(parents=True, exist_ok=True)
z=zipfile.ZipFile(DATA/'data/PXD023665/reference/MQ_txt_folder_U2OS.zip')
assert hashlib.sha256(z.read('msms.txt')).digest()==hashlib.sha256(DATA / 'data/PXD023665/reference/maxquant_U2OS/msms.txt'.read_bytes()).digest()
m=pd.read_table(z.open('msms.txt'),usecols=['id','Peptide ID','Sequence','Proteins','Raw file','Scan number'])
a=pd.read_table(z.open('peptides.txt'),usecols=['id','Sequence','Proteins','Leading razor protein','Start position','End position','Unique (Proteins)','Reverse','Potential contaminant']).rename(columns={'id':'Peptide ID'})
p['id']=p.benchmark_psm_id.str.split(':').str[-1].astype(int)
p=p.merge(m,on='id',validate='1:1').merge(a,on='Peptide ID',how='left',validate='m:1',suffixes=('','_pep'))
assert len(p)==79867 and (p.Sequence==p.peptide_sequence).all() and (p['Scan number']==p.native_scan).all() and (p['Raw file']+'.raw'==p.raw_file).all()
p['mapped']=p['Unique (Proteins)'].eq('yes') & p.Sequence.eq(p.Sequence_pep) & p.Proteins.eq(p.Proteins_pep) & p.Proteins.eq(p['Leading razor protein']) & ~p.Proteins.str.contains(';',na=True) & p['Start position'].gt(0) & (p['End position']-p['Start position']+1).eq(p.Sequence.str.len()) & p.Reverse.isna() & p['Potential contaminant'].isna()
x=p[['benchmark_psm_id','spectrum_id','Sequence','Proteins','Start position','End position','mapped','candidate_sites']].copy()
x.to_csv(NATIVE/'coordinate_audit.tsv.gz',sep='\t',index=False)
x=x[x.mapped].copy();x.candidate_sites=x.candidate_sites.str.split(';');x=x.explode('candidate_sites');x['position']=x['Start position'].astype(int)+x.candidate_sites.astype(int)-1
x['residue']=[s[int(i)-1] for s,i in zip(x.Sequence,x.candidate_sites)]
assert x.residue.isin(list('STY')).all() and x.groupby(['Proteins','position']).residue.nunique().max()==1
x.to_csv(NATIVE/'mapped_target_candidates.tsv.gz',sep='\t',index=False)
print(len(p),p.mapped.sum(),len(x),x.Proteins.nunique(),x.Sequence.nunique())
