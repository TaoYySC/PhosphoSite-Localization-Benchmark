"""Recompute the group-specific recovery/loss table (SuppFigure3A/B) on the extended Figure 3 cohort.

Re-uses ``transitions`` from the archived Figure3_Stratification_and_Recovery/build.py unchanged. The archived
``audited_inputs`` ties the cohort to the Figure 4 held-out manifest, which no longer holds for the extended
cohort, so the baseline group of every PSM is taken from the (method-independent) Figure 2 minimum-count pair.
"""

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

import importlib.util
import tarfile
from io import BytesIO
from pathlib import Path

import pandas as pd

HERE = DATA / "Figure3_Figure4_TP_Definitions/Figure3_Stratification_and_Recovery"
W = DATA / "Figure3_Figure4_TP_Definitions"
ORIG = Path(__file__).resolve().parent / 'archived/stratification_build.py'
spec = importlib.util.spec_from_file_location('orig_build', ORIG)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.OUT = HERE
m.F3 = W / 'Figure3_Reconstructed'

cohort = pd.read_parquet(W / 'Figure3_Updated/source_data/cohort_audit.parquet', columns=m.KEY + ['group', 'true_position', 'candidate_sites'])
with tarfile.open(m.F3 / 'source_data.tar.gz', 'r:gz') as archive:
    metrics = pd.read_parquet(BytesIO(archive.extractfile('pair_metrics.parquet').read()))
# group rule validated against archived Figure 3 cohort (make_cohort.py)
primary = cohort[m.KEY + ['group']]
assert set(map(tuple, metrics[m.KEY].drop_duplicates().to_numpy())) == set(map(tuple, primary[m.KEY].to_numpy()))
records = []
results = m.transitions(primary, metrics, records)
m.save(pd.DataFrame(records), 'statistical_validation')
print(results.query('group == "Overall"')[['dataset', 'strategy', 'n_psms', 'n_pairs', 'newly_true_supported', 'lost_true_supported']])
