#!/usr/bin/env python3
"""Figure 1 panels with Prosit-PTM added as a tenth method.

Reuses the frozen nine-method PSM evaluation table. Only PXD000138 and
PXD031171 are processed. Existing results stay unchanged; outputs go to
ten_dataset_v2_with_prosit_ptm.

Prosit-PTM rows come from the native Prosit-22PTM/Oktoberfest run
(results/<dataset>/paper_localization_v1/.../evaluation/fixed_cohort_localization.tsv).
Native confidence is the localization probability (loc_prob). No PSM-FDR
filter is applied; every cohort PSM keeps its best-isoform call.
"""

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

import shutil

import pandas as pd

sys.path.insert(0, str(CODE / "pipelines/localization_benchmark"))
import pipelines.localization_benchmark.ten_dataset_accuracy as core  # noqa: E402

ROOT = DATA
OLD = ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2"
NEW = ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm"
TARGET_DIR = ROOT / "Figure1_Individual_Plots/backup_with_Prosit-PTM"
DATASETS = ["PXD000138", "PXD031171"]
METHOD = "Prosit-PTM"
EVALUATIONS = {
    "PXD000138": ROOT / "results/PXD000138/paper_localization_v1/full_96_runs/evaluation/fixed_cohort_localization.tsv",
    "PXD031171": ROOT / "results/PXD031171/paper_localization_v1/main_3_runs_unfiltered/evaluation/fixed_cohort_localization.tsv",
}
PANELS = {
    "localization_accuracy": "Figure1B",
    "flr_retention": "Figure1C",
    "site_recovery_metrics": "SuppFigure1B",
    "site_recovery_at_controlled_flr": "SuppFigure1C",
    "peptide_characteristics_accuracy_PXD000138": "SuppFigure1D",
    "peptide_characteristics_accuracy_PXD031171": "SuppFigure1E",
}


def prosit_rows(inputs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for dataset in DATASETS:
        cohort = inputs[inputs.dataset == dataset].copy()
        evaluation = pd.read_csv(EVALUATIONS[dataset], sep="\t", dtype=str, keep_default_na=False)
        if dataset == "PXD031171":
            evaluation = evaluation.rename(
                columns={
                    "scan_number": "native_scan",
                    "sequence": "peptide_sequence",
                    "ground_truth_site": "truth_sites",
                }
            )
        evaluation = evaluation[["raw_file", "native_scan", "truth_sites", "pred_site", "loc_prob"]]
        evaluation["native_scan"] = evaluation["native_scan"].astype(int)
        merged = cohort.merge(
            evaluation,
            on=["raw_file", "native_scan"],
            how="left",
            suffixes=("", "_prosit"),
            validate="one_to_one",
        )
        if merged.pred_site.isna().any() or merged.pred_site.eq("").any():
            raise ValueError(f"{dataset}: cohort PSMs without a Prosit-PTM localization")
        if not merged.truth_sites.astype(str).eq(merged.truth_sites_prosit.astype(str)).all():
            raise ValueError(f"{dataset}: truth differs between the Figure 1 cohort and the Prosit evaluation")
        predicted = merged.pred_site.astype(float).astype(int).astype(str)
        correct = predicted.eq(merged.truth_sites.astype(str))
        frames.append(
            pd.DataFrame(
                {
                    "psm_id": merged.psm_id,
                    "dataset": dataset,
                    "method": METHOD,
                    "spectrum_id": merged.spectrum_id,
                    "peptide_sequence": merged.peptide_sequence,
                    "charge": merged.charge,
                    "n_phospho": merged.n_phospho,
                    "predicted_sites": predicted,
                    "truth_sites": merged.truth_sites,
                    "truth_verified": True,
                    "top_isoform_sets": predicted,
                    "tie_count": 1,
                    "prediction_valid": True,
                    "method_evaluable": True,
                    "method_supported": True,
                    "prediction_state": "valid_unique",
                    "is_correct": correct,
                    "expected_correct_credit": correct.astype(float),
                    "truth_in_top_set": correct,
                    "confidence": merged.loc_prob.astype(float),
                    "common_evaluable": merged.common_evaluable,
                    "candidate_count_observed": merged.candidate_count,
                    "candidate_count_expected": merged.candidate_count,
                    "candidate_set_verified": True,
                    "tie_set_complete": True,
                    "exclusion_reason": "",
                    "native_prediction_source": str(EVALUATIONS[dataset].parent.parent),
                    "native_method_variant": "PAPER_NATIVE_PROSIT_22PTM_OKTOBERFEST_3E0DDCC",
                    "native_execution_scope": "NEW_PAPER_PIPELINE_RUN",
                    "input_revision": "input_revision_v2",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    core.OUT = NEW
    core.METHODS = core.METHODS + [METHOD]
    core.COLORS = {**core.COLORS, METHOD: "#FF9DA7"}
    core.initialize()

    inputs = pd.read_parquet(OLD / "plot_data/input_psms.parquet")
    inputs = inputs[inputs.dataset.isin(DATASETS)].reset_index(drop=True)
    long = pd.read_parquet(OLD / "plot_data/psm_evaluation.parquet")
    long = long[long.dataset.isin(DATASETS)]
    features = pd.read_parquet(OLD / "plot_data/dataset_peptide_composition.parquet")
    features = features[features.dataset.isin(DATASETS)].reset_index(drop=True)

    prosit = prosit_rows(inputs)
    assert prosit.common_evaluable.eq(
        inputs.set_index("psm_id").loc[prosit.psm_id, "common_evaluable"].to_numpy()
    ).all()
    long = pd.concat([long, prosit.reindex(columns=long.columns)], ignore_index=True)
    core.write("psm_evaluation_with_prosit_ptm.parquet", long, "plot_data")
    core.write("input_psms.parquet", inputs, "plot_data")

    core.accuracy(long)
    core.flr_and_sites(inputs, long)
    core.stratification(features, long)

    import pipelines.localization_benchmark.ten_dataset_plots as plots

    plots.localization_accuracy()
    plots.flr()
    plots.site_comparisons()
    plots.heatmaps()

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for stem, name in PANELS.items():
        for extension in ("png", "pdf", "svg"):
            source = NEW / "figures" / f"{stem}.{extension}"
            if not source.exists():
                raise FileNotFoundError(source)
            shutil.copy2(source, TARGET_DIR / f"{name}.{extension}")
    print("saved", TARGET_DIR)


if __name__ == "__main__":
    main()
