"""Compare rebuilt T features with frozen Figure 4 candidate features."""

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

import pickle
from pipelines.external_evaluation.validation.recover_external_features import recover_t
from pipelines.external_evaluation.validation.freeze_external_model import ARCHIVE, K, S, np, pd

features = pd.read_parquet(ARCHIVE/'source_feature_definitions/candidate_features.parquet')
terms = [c for c in features if c.startswith(('T_', 'MT_'))]
with (S/'payload.pkl').open('rb') as handle:
    payload = pickle.load(handle)
ids = features[[K,'dataset']].drop_duplicates().groupby('dataset',group_keys=False).sample(n=64,random_state=51)
for pid in ids[K]:
    peptide = payload[pid]
    old = features.loc[features[K].eq(pid)].set_index('site').sort_index()[terms]
    new = recover_t(peptide['query'],peptide).set_index('site').sort_index()[terms]
    pd.testing.assert_index_equal(new.index,old.index)
    np.testing.assert_allclose(new,old,atol=1e-12,rtol=0)
print('128 development-reference PSMs matched every archived T feature.')
