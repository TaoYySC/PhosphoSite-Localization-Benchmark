#!/usr/bin/env python3
"""Build the nine-method localization tables used by merge and Figure 5.

Reads manuscript localization inputs and the native nine-method evaluations,
then writes ten_dataset_v2/plot_data/{input_psms,psm_evaluation,dataset_peptide_composition}.parquet.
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

import json

import pandas as pd

sys.path.insert(0, str(CODE / "pipelines/localization_benchmark"))
import pipelines.localization_benchmark.ten_dataset_accuracy as core  # noqa: E402

ROOT = DATA
PREPARED = ROOT / "results/nine_method_benchmark/manuscript_prepared_inputs"
RERUN = ROOT / "results/nine_method_benchmark/manuscript_rerun_v1"
OUT = ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2"
DATASETS = [
    "PXD000138",
    "PXD031171",
    "PXD007058",
    "PXD014525",
    "PXD028601",
    "PXD008707",
    "PXD013210",
    "PXD000759",
]
METHODS = [
    "PhosphoRS",
    "AScorePro",
    "PTMProphet",
    "LuciPHOr2",
    "DeepFLR",
    "DeepMS2-phospho",
    "PhosSight",
    "DeepRescore2",
    "MaxQuant",
]


def selected_source(dataset: str, method: str) -> Path:
    status_path = RERUN / "benchmark_execution_status.csv"
    if status_path.is_file():
        status = pd.read_csv(status_path)
        hit = status[(status.dataset == dataset) & (status.method == method)]
        if len(hit) and str(hit.iloc[0].get("source") or ""):
            source = Path(str(hit.iloc[0]["source"]))
            evaluation = source / "native" / method / "evaluation/psm_results.parquet"
            if evaluation.is_file():
                return source
    for repeat in (1, 2, 3):
        source = RERUN / "runs" / dataset / method / f"repeat_{repeat}"
        evaluation = source / "native" / method / "evaluation/psm_results.parquet"
        if evaluation.is_file():
            return source
    raise FileNotFoundError(f"Missing native evaluation for {dataset} {method}")


def load_inputs() -> pd.DataFrame:
    frames = []
    for dataset in DATASETS:
        folder = PREPARED / dataset
        if not (folder / "benchmark_psm.tsv").is_file():
            folder = RERUN / "frozen_inputs" / dataset
        bench = pd.read_csv(folder / "benchmark_psm.tsv", sep="\t", keep_default_na=False, dtype=str)
        truth = pd.read_csv(folder / "verified_truth.tsv", sep="\t", keep_default_na=False, dtype=str)
        merged = bench.merge(truth[["psm_id", "true_phospho_sites", "truth_evidence_level", "truth_validity"]], on="psm_id", validate="one_to_one")
        if not merged.truth_validity.eq("VERIFIED").all():
            raise ValueError(f"{dataset}: unverified truth rows in localization inputs")
        merged["truth_sites"] = merged["true_phospho_sites"].astype(str)
        merged["dataset"] = dataset
        for column in ["charge", "n_phospho", "candidate_count", "native_scan"]:
            merged[column] = pd.to_numeric(merged[column], errors="raise")
        merged["precursor_mz"] = pd.to_numeric(merged["precursor_mz"], errors="raise")
        frames.append(merged)
    return pd.concat(frames, ignore_index=True)


def load_evaluation(inputs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for dataset in DATASETS:
        cohort = inputs[inputs.dataset.eq(dataset)]
        for method in METHODS:
            source = selected_source(dataset, method)
            path = source / "native" / method / "evaluation/psm_results.parquet"
            frame = pd.read_parquet(path)
            if set(frame.psm_id) != set(cohort.psm_id):
                raise ValueError(f"{dataset} {method}: evaluation PSM IDs differ from localization inputs")
            frame = frame.set_index("psm_id").loc[cohort.psm_id].reset_index()
            frame["dataset"] = dataset
            frame["method"] = method
            frame["native_prediction_source"] = str(source / "native" / method)
            frame["native_method_variant"] = "CURRENT_NATIVE_CONFIG"
            frame["native_execution_scope"] = "MANUSCRIPT_RERUN"
            frame["input_revision"] = "manuscript_prepared_inputs"
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    core.OUT = OUT
    core.METHODS = METHODS
    core.DATASETS = DATASETS
    core.initialize()
    inputs = load_inputs()
    long = load_evaluation(inputs)
    common = long.groupby(["dataset", "psm_id"]).method_evaluable.agg(["all", "count"])
    common_ids = set(common[(common["all"]) & (common["count"] == len(METHODS))].index)
    long["common_evaluable"] = [(dataset, psm_id) in common_ids for dataset, psm_id in zip(long.dataset, long.psm_id)]
    inputs["common_evaluable"] = [(dataset, psm_id) in common_ids for dataset, psm_id in zip(inputs.dataset, inputs.psm_id)]
    inputs["primary_macro_dataset"] = True
    from pipelines.localization_benchmark.luciphor_native_scores import apply as recover_native_scores

    long, _ = recover_native_scores(long, OUT, core.digest)
    OUT.joinpath("plot_data").mkdir(parents=True, exist_ok=True)
    inputs.to_parquet(OUT / "plot_data/input_psms.parquet", index=False)
    long.to_parquet(OUT / "plot_data/psm_evaluation.parquet", index=False)
    features = core.feature_frame(inputs)
    features.to_parquet(OUT / "plot_data/dataset_peptide_composition.parquet", index=False)
    (OUT / "audits").mkdir(parents=True, exist_ok=True)
    (OUT / "audits/manuscript_sources.json").write_text(
        json.dumps(
            {
                "prepared_inputs": str(PREPARED),
                "rerun": str(RERUN),
                "datasets": DATASETS,
                "methods": METHODS,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("saved", OUT / "plot_data")


if __name__ == "__main__":
    main()
