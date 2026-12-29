"""Recompute the S3A peak-quality tables (source of SuppFigure3C-E) on the extended Figure 3 cohort.

Uses ``peak_quality`` from the archived Figure3_Supplementary_Final/build.py unchanged (all its internal consistency
assertions stay active). Only the cohort-size ledger ``audit_cohorts`` is replaced by checks that tie the replay to
the recomputed Figure3_Updated paired states.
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
from pathlib import Path

import numpy as np
import pandas as pd

HERE = DATA / "Figure3_Figure4_TP_Definitions/Figure3_Supplementary_Final"
W = DATA / "Figure3_Figure4_TP_Definitions"
spec = importlib.util.spec_from_file_location('orig_supp', Path(__file__).resolve().parent / 'archived/supplementary_build.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.OUT, m.ROOT, m.RECON, m.UPDATED = HERE, W, W / 'Figure3_Reconstructed', W / 'Figure3_Updated'

with tarfile.open(m.RECON / 'source_data.tar.gz', 'r:gz') as archive:
    metrics = m.archive_read(archive, 'pair_metrics.parquet')
    trace = m.archive_read(archive, 'assignment_trace.parquet')
frozen = pd.read_parquet(m.UPDATED / 'source_data/paired_states.parquet')
frozen = frozen[frozen.strategy.isin(m.STRATEGIES)].set_index(m.STRAT_KEY).sort_index()
current = metrics.set_index(m.STRAT_KEY, verify_integrity=True).sort_index()
assert current.index.equals(frozen.index)
for column, reference in [('state', 'state'), ('strict', 'strict_called'), ('peak_gained', 'new_sd_peak_assignments')]:
    np.testing.assert_array_equal(current[column], frozen[reference])
m.peak_quality(metrics, trace)
print('S3A tables written')
