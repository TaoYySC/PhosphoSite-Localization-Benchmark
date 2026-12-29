"""Paths and constants — native predicted-spectrum information only (no Fig 3A families)."""
from __future__ import annotations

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

import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

OUT = DATA / "results/manuscript_figures/main/Figure3B_Independent_Predicted_Spectrum_Information/v20261214_formal"
LEGACY = OUT.parent
MAIN = LEGACY.parent
ROOT = DATA

ABL = MAIN / "figure3B_theoretical_fragment_ablation"
INFO = MAIN / "Figure3A_Theoretical_Fragment_Information"
MECH = MAIN / "Figure3_Final_Mechanistic_Analysis"

PAYLOAD = ABL / "B0_1_reference_selection" / "payload.pkl"
HELD_OUT = INFO / "tables" / "held_out_features.parquet"
F2_PRED = MECH / "plot_data" / "orthogonal_psm_predictions.parquet"

DEEPFLR_CACHE = ROOT / "results/relocalization_v2/cache/deepflr_predicted_spectra"
DEEPMS2_ROOT = ROOT / "results/three_methods_reproduction/DeepMS2-phospho"
PDEEP3_REL = (
    "results/{dataset}/strict_frozen_zero_shot_fullcohort_v1/raw/phossight_components/pdeep3_predictions.txt"
)

BASE_PYTHON = Path(os.environ.get("BASE_PYTHON", "python"))

PREDICTORS = ["DeepFLR", "DeepMS2", "pDeep3"]
DS = ["PXD000138", "PXD031171"]
KEY = ["dataset", "psm_id"]
TOL = 0.02
IDENT = 1e-6

COLORS = {
    "potential": "#D7E3EF",
    "represented": "#83B6AE",
    "experimental": "#326B9F",
    "shuffled": "#C4CDD5",
    "text": "#222222",
    "grid": "#E8E8E8",
}

DEEPMS2_RAW_CHANNELS = [
    "b1", "b2", "bn1", "bn2", "bo1", "bo2", "y1", "y2", "yn1", "yn2", "yo1", "yo2",
]
PDEEP3_CHANNELS = ["b1", "b2", "y1", "y2", "bp1", "bp2", "yp1", "yp2"]
PDEEP3_LINES = {
    "b+1": "b1", "b+2": "b2", "y+1": "y1", "y+2": "y2",
    "b+1-ModLoss": "bp1", "b+2-ModLoss": "bp2",
    "y+1-ModLoss": "yp1", "y+2-ModLoss": "yp2",
}

for sub in (
    "tables", "cache", "figures/supplementary", "figures/main", "plot_data", "captions", "audits",
):
    (OUT / sub).mkdir(parents=True, exist_ok=True)