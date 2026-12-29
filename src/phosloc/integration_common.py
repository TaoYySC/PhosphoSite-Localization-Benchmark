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

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT = DATA / "results/manuscript_figures/main/Figure4_Condition_Dependent_Information_Utilization"
MAIN = ROOT.parent
TARGET = MAIN / 'Figure4_Targeted_Diagnostic_Information_Utilization'
PRELIM = MAIN / 'Figure4_Preliminary_Diagnostic_Information_Utilization'
MECH = MAIN / 'Figure4_Mechanistic_Validation_and_Scientific_Synthesis'
FIG3 = MAIN / 'Figure34_PNG/focused/figure3_v2'
sys.path.insert(1, str(CODE / 'src/phosloc'))
from phosloc.integration_base import calibrate, digest, meta

S = TARGET/'input_manifest'
E = TARGET/'candidate_evidence'
V = TARGET/'candidate_scores'
K = 'psm_id'
CLUSTER = 'leakage_cluster'
KEYS = [K,'site']
CONFIGS = {'C0':'','CT':'T','CP':'P','CE':'E','CTP':'TP','CTE':'TE','CPE':'PE','CTPE':'TPE'}
MATCHED = {'PXD000138':('O3','D3'), 'PXD031171':('O4','D4')}
SEED = 20261214
NBOOT = 5000


def save(frame,path):
    pd.DataFrame(frame).to_csv(ROOT/path,index=False,na_rep='NA')


def read(path, **kwargs):
    return pd.read_parquet(path,**kwargs)
