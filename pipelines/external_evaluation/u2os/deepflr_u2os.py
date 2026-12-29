"""Generate residue swaps and cache the released checkpoint predictions by chemistry and charge."""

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

import sys,random,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from transformers import BertConfig
R=DATA;sys.path.insert(0,str(CODE))
from adapters.deepflr.benchmark import BenchmarkDataset,collate_benchmark,model_inputs,build_model,load_vocab,candidate_decoration
T=R/'tools/DeepFLR';rng=random.Random(101)
p=pd.read_table(R/'results/PXD023665/nine_tools/inference/benchmark_psm.tsv',dtype={'oxidation_sites':str},keep_default_na=False)
assert len(p)==79867 and p.spectrum_id.is_unique and p.n_phospho.eq(1).all()
rows=[];keys={}
for r in p.itertuples():
    s=r.peptide_sequence;sites=list(map(int,r.candidate_sites.split(';')));ox=set(int(i) for i in r.oxidation_sites.split(';') if i)
    assert sites==[i for i,x in enumerate(s,1) if x in 'STY'] and 'C' not in s
    pool=[i for i,x in enumerate(s,1) if x not in 'STY' and i not in ox]
    sampled=rng.sample(pool,len(sites)) if len(pool)>=len(sites) else pool
    for i,j in [(i,i) for i in sites]+list(zip(sites,sampled)):
        a=list(s);a[i-1],a[j-1]=a[j-1],a[i-1];a=''.join(a)
        assert sorted(a)==sorted(s) and a[j-1] in 'STY' and all(a[k-1]=='M' for k in ox)
        key=(a,j,r.oxidation_sites,r.charge);idx=keys.setdefault(key,len(keys));rows.append((r.psm_id,idx,i,j,i!=j))
x=pd.DataFrame(rows,columns=['psm_id','prediction_id','source_site','site','decoy']);assert (~x.decoy).sum()==324788
NATIVE.mkdir(parents=True, exist_ok=True)
x.to_csv(NATIVE/'bio_candidates.tsv.gz',sep='\t',index=False);pd.DataFrame(list(keys),columns=['sequence','site','oxidation','charge']).to_csv(NATIVE/'bio_prediction_index.tsv.gz',sep='\t',index_label='prediction_id')
print(len(x),len(keys),flush=True)
device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');print(device,flush=True)
model=build_model(str(T),BertConfig());model.load_state_dict(torch.load(R/'results/PXD000138/pretrained_localization_benchmark_v1/deepflr/checkpoint.pt',map_location='cpu')['model_state_dict'],strict=True);model.to(device).eval();vocab=load_vocab(T/'phosT/phosT_vocab');torch.backends.cuda.matmul.allow_tf32=False
pred=np.lib.format.open_memmap(NATIVE/'bio_predictions.npy',mode='w+',dtype='float32',shape=(len(keys),29*36));order=sorted(keys,key=lambda k:len(k[0]))
with torch.no_grad():
    for start in range(0,len(keys),128):
        batch=order[start:start+128];records=[dict(spectrum_id=str(keys[k]),sequence=k[0],decoration=candidate_decoration(k[0],str(k[1]),k[2]),charge=k[3],ions=np.zeros((len(k[0])-1,36),dtype=np.float32)) for k in batch]
        ds=BenchmarkDataset(records,vocab);b=collate_benchmark([ds[i] for i in range(len(batch))]);y=model(**model_inputs(b,device))['pred'].detach().cpu().numpy()
        for k,v in zip(batch,y):pred[keys[k],:(len(k[0])-1)*36]=v[:(len(k[0])-1)*36]
        if start%12800==0:print(start,flush=True)
pred.flush();assert np.isfinite(pred).all() and (pred.max(axis=1)>0).all();print('complete')
