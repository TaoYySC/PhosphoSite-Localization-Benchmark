#!/usr/bin/env python3
"""Invoke unmodified upstream pDeep2 with explicit isotope composition features."""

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

import argparse,json,sys,inspect,textwrap
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--nce',type=float,default=.30);p.add_argument('--instrument',default='QE');a=p.parse_args()
root=DATA;up=root/'tools/pDeep2_native';sys.path.insert(0,str(up))
from model.fragmentation_config import HCD_AllMod_Config
from model.featurize import Ion2Vector
from model.load_data import load_peptides_as_buckets
from model.lstm_tf import IonLSTM
from model import featurize

# Upstream has a comparison instead of an assignment for the first residue:
# `if idx ==0 or idx == 1: idx == 0`. This shifts a position-1 modification
# to residue 2. Repair only this indexing typo in the runtime converter;
# preserve upstream source files, checkpoint tensors and scoring functions.
original_feature_function=inspect.getsource(Ion2Vector.FeaturizeOnePeptide)
needle='if idx ==0 or idx == 1: idx == 0'
assert original_feature_function.count(needle)==1
fixed_feature_function=textwrap.dedent(original_feature_function.replace(needle,'if idx ==0 or idx == 1: idx = 0'))
scope=dict(featurize.__dict__);exec(compile(fixed_feature_function,'pdeep2_first_residue_index_fix','exec'),scope)
Ion2Vector.FeaturizeOnePeptide=scope['FeaturizeOnePeptide']

config=HCD_AllMod_Config();config.SetFixMod([]);config.SetIonTypes(['b{}','y{}','b{}-ModLoss','y{}-ModLoss'])
config.max_var_mod_num=100
records=json.loads(a.input.read_text());peptides=[[r['sequence'],r['pdeep_modification'],int(r['charge'])] for r in records]
converter=Ion2Vector(config)
features={name:converter.mod_feature[name].tolist() for name in ['Label_13C(6)15N(2)[K]','Label_13C(6)15N(4)[R]']}
assert all(np.any(x) for x in features.values())
# Verify actual feature tensors against every source modification position,
# including position 1, before invoking the native network.
for sequence,modinfo,charge in peptides:
 expected=np.zeros((len(sequence),converter.mod_feature_size),dtype=np.int8)
 for item in modinfo.split(';'):
  position,name=item.split(',',1);expected[int(position)-1]=converter.mod_feature[name]
 actual=converter.FeaturizeOnePeptide(sequence,modinfo,charge)[1]
 np.testing.assert_array_equal(actual,np.concatenate([expected[:-1],expected[1:]],axis=1))
buckets=load_peptides_as_buckets(peptides,config,a.nce,a.instrument)
assert sum(len(v[-1]) for v in buckets.values())==len(records),'Native featurizer excluded inputs'
model=IonLSTM(config);model.num_threads=4
model.LoadModel(str(up/'tf-models/model-180921-modloss/pretrain-180921-modloss-transfer-AllMod.ckpt'))
assert int(model._prediction.shape[-1])==config.GetTFOutputSize()
predicted=model.Predict(buckets);lookup={}
for length,values in buckets.items():
 for key,arr in zip(values[-1],predicted[length][-1]):
  assert arr.shape==(length-1,8) and np.isfinite(arr).all() and np.max(arr)>0
  lookup[str(key)]=arr
model.close_session()
outputs=[];raw=[]
for r in records:
 arr=lookup['{}|{}|{}'.format(r['sequence'],r['pdeep_modification'],r['charge'])]
 # Native pDeep2 uses cleavage order for every column; DeepMS2 stores y ions
 # by fragment number, as its official pDeep2 converter reverses y arrays.
 ions={}
 for index,key in enumerate(['b1','b2','y1','y2','bp1','bp2','yp1','yp2']):
  v=arr[:,index];ions[key]=(v[::-1] if key.startswith('y') else v).tolist()
 outputs.append(dict(peptide=r['sequence'],modification=r['native_modification'],charge=int(r['charge']),ions=ions))
 raw.append(dict(reference_id=r['reference_id'],native_key='{}|{}|{}'.format(r['sequence'],r['pdeep_modification'],r['charge']),raw_prediction=arr.tolist()))
a.output.write_text(json.dumps(outputs)+'\n')
a.output.with_name('raw_predictions.json').write_text(json.dumps(raw)+'\n')
a.output.with_name('feature_contract.json').write_text(json.dumps(dict(native_heavy_features=features,nce=a.nce,instrument=a.instrument,
 configuration_origin='pDeep2 AllMod configuration; four native ion types from upstream transfer_train.py',
 model='pretrain-180921-modloss-transfer-AllMod.ckpt',weights_changed=False,
 isotope_specific_training_claimed=False,unknown_modification_fallback_used=False,
 source_modification_position_features_verified=True,first_residue_feature_index_typo_fixed=True,
 original_feature_function=original_feature_function,fixed_feature_function=fixed_feature_function),indent=2)+'\n')
print('PDEEP2_HEAVY_PREDICTIONS',len(outputs),flush=True)
