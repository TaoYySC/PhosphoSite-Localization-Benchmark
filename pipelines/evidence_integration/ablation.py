#!/usr/bin/env python3
"""Fit native-score-only, evidence-only and combined reranking models."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import DATA

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = DATA
W = ROOT / "results/unified_strict_accuracy/figure4"
MAIN = ROOT / "results/manuscript_figures/main"
ARCHIVE = MAIN / "Figure4_Condition_Dependent_Information_Utilization"
K = "psm_id"
KEYS = [K, "site"]
METHODS = (
    "AScorePro", "Andromeda", "DeepFLR", "DeepMS2", "DeepRescore2",
    "LuciPHOr2", "PTMProphet", "PhosSight", "PhosphoRS", "Prosit-PTM",
)
OUT = W / "ablation"


def center_scale_fit(frame, terms):
    values = frame[terms].to_numpy(float)
    values -= frame.groupby(K, sort=False)[terms].transform("mean").to_numpy()
    truth = frame.site.astype(str).eq(frame.true_position.astype(str)).to_numpy()
    train = frame.fold.gt(0).to_numpy()
    scale = values[train].std(axis=0)
    scale[scale < 1e-10] = 1
    fit = LogisticRegression(C=1, max_iter=1000).fit(values[train] / scale, truth[train])
    test = frame.fold.lt(0).to_numpy()
    scores = (values[test] @ (fit.coef_[0] / scale)).round(12)
    scored = frame.loc[test, KEYS + ["true_position", "group", "leakage_cluster", "dataset"]].copy()
    scored["score"] = scores
    top = scored.score.eq(scored.groupby(K).score.transform("max"))
    winners = scored[top].groupby(K).agg(top_count=("site", "size"), top_site=("site", "first"), truth=("true_position", "first"))
    unique = winners.top_count.eq(1)
    correct = unique & winners.top_site.astype(str).eq(winners.truth.astype(str))
    return correct, unique


def load_features(strategies):
    terms = strategies["TP"]
    cohort = pd.read_parquet(W / "inputs/cohort.parquet")
    feature_path = W / "inputs/candidate_features.parquet"
    if not feature_path.is_file():
        raise FileNotFoundError(feature_path)
    features = pd.read_parquet(feature_path)
    features = features[features.psm_id.isin(set(cohort.psm_id))].copy()
    features["site"] = features.site.astype(str)
    meta = cohort[[K, "dataset", "fold", "true_position", "leakage_cluster", "group", "partition"]].copy()
    meta["true_position"] = meta.true_position.astype(str)
    drop = [column for column in ["dataset", "fold", "true_position", "leakage_cluster", "group", "partition"] if column in features.columns]
    features = features.drop(columns=drop).merge(meta, on=K, validate="many_to_one")
    missing = [column for column in terms if column not in features.columns]
    if missing:
        raise RuntimeError(f"candidate features missing columns: {missing}")
    return cohort, features


def main():
    from pipelines.evidence_integration.fit_evaluate import (
        EVAL_NAME, METHODS as FIT_METHODS, load_method_scores, original_calls,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    blocks = json.loads((ARCHIVE / "source_feature_definitions/blocks.json").read_text())
    strategies = {
        "T": blocks["T"] + blocks["MT"],
        "P": blocks["P_mass"] + blocks["P_intensity"] + blocks["MP"],
    }
    strategies["TP"] = strategies["T"] + strategies["P"]
    cohort, features = load_features(strategies)
    evaluation_paths = [
        ROOT / "results/unified_strict_accuracy/figure1/plot_data/psm_evaluation_strict.parquet",
        MAIN / "Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm/plot_data/psm_evaluation_with_prosit_ptm.parquet",
    ]
    evaluation = None
    for path in evaluation_paths:
        if path.is_file():
            evaluation = pd.read_parquet(
                path,
                columns=["dataset", K, "method", "spectrum_id", "native_prediction_source", "top_isoform_sets"],
            )
            break
    if evaluation is None:
        raise FileNotFoundError("ten-method evaluation table was not found")
    evaluation = evaluation[evaluation.dataset.isin(["PXD000138", "PXD031171"]) & evaluation[K].isin(set(cohort[K]))]
    held = cohort[cohort.partition.eq("held_out") & cohort.group.isin(["G2", "G3"])].copy()

    evidence_models = {}
    for dataset, local in cohort.groupby("dataset", sort=True):
        candidates = features[features.dataset.eq(dataset)].sort_values(KEYS)
        for strategy, cols in strategies.items():
            evidence_models[(dataset, strategy)] = center_scale_fit(candidates, cols)

    rows = []
    for dataset, local in cohort.groupby("dataset", sort=True):
        candidates = features[features.dataset.eq(dataset)].copy()
        local_eval = evaluation[evaluation.dataset.eq(dataset)]
        held_ids = held[held.dataset.eq(dataset)].set_index(K)
        for method in FIT_METHODS:
            scores = load_method_scores(local_eval, local, method)
            frame = candidates.merge(scores, on=KEYS, how="left", validate="one_to_one").sort_values(KEYS)
            tops = local_eval[local_eval.method.eq(EVAL_NAME.get(method, method))].set_index(K).top_isoform_sets.astype(str)
            original_correct, _, _ = original_calls(scores, local, tops)
            original_unique = tops.str.split("|").map(len).eq(1)
            native_correct, native_unique = center_scale_fit(frame, ["native_score"])
            for strategy, cols in strategies.items():
                evidence_correct, evidence_unique = evidence_models[(dataset, strategy)]
                combined_correct, combined_unique = center_scale_fit(frame, ["native_score"] + cols)
                for group, mask in held_ids.groupby("group"):
                    ids = mask.index
                    family = mask.leakage_cluster
                    for condition, correct, unique in (
                        ("Original", original_correct, original_unique),
                        ("Native score only", native_correct, native_unique),
                        ("Expanded evidence only", evidence_correct, evidence_unique),
                        ("Combined", combined_correct, combined_unique),
                    ):
                        rows.append(pd.DataFrame({
                            K: ids,
                            "dataset": dataset,
                            "group": group,
                            "method": method,
                            "strategy": strategy,
                            "condition": condition,
                            "family": family.to_numpy(),
                            "correct": correct.reindex(ids).to_numpy(),
                            "unique": unique.reindex(ids).to_numpy(),
                        }))
            print(dataset, method, "ablation", flush=True)

    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_parquet(OUT / "ablation_psm_predictions.parquet", index=False)
    print("wrote", OUT / "ablation_psm_predictions.parquet", len(predictions), flush=True)


if __name__ == "__main__":
    main()
