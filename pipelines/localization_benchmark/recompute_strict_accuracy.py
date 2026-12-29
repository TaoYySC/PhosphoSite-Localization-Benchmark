#!/usr/bin/env python3
"""Recompute Figure 1 with the Figure 4/5 strict localization rule.

A call is correct only when it is a unique top candidate equal to the reference
site. Tied calls stay in the denominator, count as incorrect, and contribute no
site to the site-recovery summaries. Original evaluation tables are not modified.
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

from pathlib import Path
import shutil
import sys

import pandas as pd

ROOT = DATA
sys.path.insert(0, str(CODE / "pipelines/localization_benchmark"))
import pipelines.localization_benchmark.ten_dataset_accuracy as core  # noqa: E402
import pipelines.localization_benchmark.ten_dataset_plots as plots  # noqa: E402

SOURCE = ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm"
FEATURES = ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/dataset_peptide_composition.parquet"
OUT = ROOT / "results/unified_strict_accuracy/figure1"
TARGET = ROOT / "Figure1_Individual_Plots/unified_strict_accuracy"
DATASETS = ["PXD000138", "PXD031171"]
PANELS = {
    "localization_accuracy": "Figure1B",
    "flr_retention": "Figure1C",
    "site_recovery_metrics": "SuppFigure1B",
    "site_recovery_at_controlled_flr": "SuppFigure1C",
    "peptide_characteristics_accuracy_PXD000138": "SuppFigure1D",
    "peptide_characteristics_accuracy_PXD031171": "SuppFigure1E",
}


def strict_calls(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    unique = out.method_evaluable & out.tie_count.eq(1)
    site_match = out.predicted_sites.astype(str).eq(out.truth_sites.astype(str))
    out["is_correct"] = unique & site_match
    # Tied calls do not contribute a site under the strict rule.
    out.loc[~unique, "predicted_sites"] = ""
    out["prediction_state"] = out.prediction_state.where(~out.tie_count.gt(1), "valid_tied")
    return out


def main() -> None:
    core.OUT = OUT
    core.METHODS = [
        "PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "DeepFLR",
        "DeepMS2-phospho", "PhosSight", "DeepRescore2", "MaxQuant", "Prosit-PTM",
    ]
    core.COLORS = {
        **core.COLORS,
        "Prosit-PTM": "#FF9DA7",
    }
    core.initialize()
    inputs = pd.read_parquet(SOURCE / "plot_data/input_psms.parquet")
    inputs = inputs[inputs.dataset.isin(DATASETS)].reset_index(drop=True)
    long = pd.read_parquet(SOURCE / "plot_data/psm_evaluation_with_prosit_ptm.parquet")
    long = strict_calls(long[long.dataset.isin(DATASETS)].copy())
    features = pd.read_parquet(FEATURES)
    features = features[features.dataset.isin(DATASETS)].reset_index(drop=True)

    core.write("psm_evaluation_strict.parquet", long, "plot_data")
    core.write("input_psms.parquet", inputs, "plot_data")
    core.accuracy(long)
    core.flr_and_sites(inputs, long)
    core.stratification(features, long)

    plots.localization_accuracy()
    plots.flr()
    plots.site_comparisons()
    plots.heatmaps()

    TARGET.mkdir(parents=True, exist_ok=True)
    for stem, name in PANELS.items():
        for extension in ("png", "pdf", "svg"):
            source = OUT / "figures" / f"{stem}.{extension}"
            if source.exists():
                shutil.copy2(source, TARGET / f"{name}.{extension}")
    summary = pd.read_csv(OUT / "summaries/localization_accuracy_by_dataset.csv")
    print(summary[["dataset", "method", "common_accuracy", "tied_localization_rate"]].to_string(index=False))
    print("saved", TARGET)


if __name__ == "__main__":
    main()
