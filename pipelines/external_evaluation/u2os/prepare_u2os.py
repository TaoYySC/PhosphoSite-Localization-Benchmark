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
import pandas as pd
R=DATA
NATIVE.mkdir(parents=True, exist_ok=True)
meta=pd.read_parquet(R/'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet',columns=['psm_id'])
rows=[]
for ds in ['PXD007058','PXD014525','PXD013210']:
    base=R/'results'/ds/'benchmark_inputs/msfragger_primary'
    p=pd.read_table(base/'common/psm_manifest.tsv').merge(meta[['psm_id']],left_on='source_psm_id',right_on='psm_id',validate='1:1')
    assert p.other_modifications.eq('[]').all() and p.n_phospho.eq(1).all()
    p['SourceFile']=p.raw_file.map(lambda x:Path(x).stem)
    p['Spectrum']=p.native_scan
    assert not p.duplicated(['SourceFile','Spectrum']).any()
    rows.append(p)
p=pd.concat(rows,ignore_index=True)
p.to_csv(NATIVE/'inputs.tsv',sep='\t',index=False)
# The generator removes the input mark before enumerating every STY position.
p['Modified sequence']=[s[:i]+'(Phospho (STY))'+s[i:] for s,i in zip(p.peptide_sequence,p.candidate_sites.str.split(';').str[0].astype(int))]
p[['SourceFile','Spectrum','charge','Modified sequence']].set_axis(['Raw file','Scan number','Charge','Modified sequence'],axis=1).to_csv(NATIVE/'generator.tsv',sep='\t',index=False)
print(p.groupby('dataset').size())
