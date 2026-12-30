#!/usr/bin/env python3
"""Refit T, P and TP for ten methods on the six additional datasets.

Within each dataset, peptide families stay in one fold. Models are fitted on
four folds and scored on the remaining fold. A call is correct only when the
reference site is the unique top-ranked candidate.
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

import importlib.util
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = DATA
WORK = ROOT / "Figure5_Prosit_Workspace"
MAIN = ROOT / "results/manuscript_figures/main"
FIG1 = MAIN / "Figure1_Benchmark/ten_dataset_v2"
K = "psm_id"
KEYS = [K, "site"]
DATASETS = ["PXD007058", "PXD014525", "PXD028601", "PXD008707", "PXD013210", "PXD000759"]
METHODS = (
    "PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "MaxQuant",
    "DeepFLR", "DeepMS2-phospho", "DeepRescore2", "PhosSight", "Prosit-PTM",
)
STRATEGIES = ("T", "P", "TP")

sys.path.insert(0, str(CODE / "pipelines/external_evaluation/validation"))
from pipelines.external_evaluation.validation.freeze_external_model import center, fit, outcomes  # noqa: E402
from pipelines.external_evaluation.validation.all_native_tpe_accuracy import load_scores  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "figure5_evaluate", CODE / "pipelines/external_evaluation/validation/evaluate_external_datasets.py")
original_evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original_evaluation)
group_spec = importlib.util.spec_from_file_location(
    "figure5_groups", CODE / "pipelines/external_evaluation/validation/analyze_external_predictions.py")
group_mod = importlib.util.module_from_spec(group_spec)
group_spec.loader.exec_module(group_mod)


def add_states(frame):
    truth_in_top = [str(truth) in str(top).split("|") for truth, top in zip(frame.truth_sites, frame.Original_top_set)]
    frame["original_state"] = np.select(
        [frame.Original_correct, frame.Original_unique, truth_in_top],
        ["Correct unique", "Wrong unique", "Top tie includes truth"], default="Top tie excludes truth")
    frame["enhanced_state"] = np.select(
        [frame.Enhanced_correct, frame.Enhanced_unique], ["Correct unique", "Wrong unique"], default="Top tie")
    return frame


def assign_folds(meta):
    meta = meta.copy()
    meta["family"] = original_evaluation.assign_families(meta)
    meta["fold"] = -1
    for dataset, group in meta.groupby("dataset", sort=True):
        pending = group.sort_values(["family", K])
        n_splits = min(5, pending.family.nunique())
        if n_splits < 2:
            raise RuntimeError(f"{dataset} does not have enough peptide families for cross-validation")
        fold = pd.Series(-1, index=pending.index)
        for index, (_, test) in enumerate(GroupKFold(n_splits).split(pending, groups=pending.family.to_numpy())):
            fold.iloc[test] = index
        meta.loc[fold.index, "fold"] = fold.astype(int)
    assert meta.groupby(["dataset", "family"]).fold.nunique().eq(1).all()
    return meta


def method_scores(evaluation, cohort, method):
    if method == "Prosit-PTM":
        scores = pd.read_parquet(WORK / "prosit_candidate_scores.parquet")
        scores["site"] = scores.site.astype(str)
        return scores[scores[K].isin(set(cohort[K]))][KEYS + ["native_score"]]
    local = evaluation[
        evaluation.method.eq(method) & evaluation[K].isin(set(cohort[K]))
        & evaluation.method_evaluable & evaluation.native_prediction_source.notna()
    ].copy()
    score_name = {"MaxQuant": "Andromeda", "DeepMS2-phospho": "DeepMS2"}.get(method, method)
    scores = load_scores(local, score_name)
    scores["site"] = scores.site.astype(str)
    return scores


def native_calls(evaluation, method):
    if method == "Prosit-PTM":
        return None
    return evaluation[evaluation.method.eq(method)].set_index(K).top_isoform_sets.astype(str)


def main() -> None:
    definitions = json.loads((MAIN / "Figure4_Condition_Dependent_Information_Utilization/source_feature_definitions/blocks.json").read_text())
    strategies = {
        "T": definitions["T"] + definitions["MT"],
        "P": definitions["P_mass"] + definitions["P_intensity"] + definitions["MP"],
    }
    strategies["TP"] = strategies["T"] + strategies["P"]
    t_features = pd.read_parquet(ROOT / "Figure5_Final/external_T_features.parquet")
    p_features = pd.read_parquet(ROOT / "Figure5_Reproducibility/external_P_features.parquet")
    features = t_features.merge(p_features, on=KEYS, validate="one_to_one")
    features["site"] = features.site.astype(str)
    inputs = pd.read_parquet(FIG1 / "plot_data/input_psms.parquet")
    inputs = inputs.loc[inputs.dataset.isin(DATASETS)].copy()
    evaluation = pd.read_parquet(FIG1 / "plot_data/psm_evaluation.parquet")
    evaluation = evaluation.loc[evaluation.dataset.isin(DATASETS)].copy()
    shared = features[K].drop_duplicates()
    meta = inputs.loc[inputs[K].isin(set(shared)), ["dataset", K, "peptide_sequence", "synthetic_family_component",
                                                     "truth_sites", "candidate_sites", "raw_file", "native_scan"]].drop_duplicates(K)
    meta = assign_folds(meta)
    meta.to_csv(WORK / "psm_folds.tsv", sep="\t", index=False)
    groups = group_mod.assign_groups(meta.assign(fold=meta.fold, family=meta.family, truth_sites=meta.truth_sites))
    meta = meta.merge(groups[[K, "group"]], on=K, how="left", validate="one_to_one")

    accuracy_rows, pooled, coefficients = [], [], []
    for method in METHODS:
        scores = method_scores(evaluation, meta, method)
        legal = meta.set_index(K).candidate_sites.map(lambda value: set(str(value).split(";")))
        complete = scores.groupby(K).site.agg(set)
        finite = scores.assign(finite=np.isfinite(scores.native_score)).groupby(K).finite.all()
        keep = [pid for pid in complete.index if pid in legal.index and finite.get(pid, False) and complete.at[pid] == legal.at[pid]]
        local_meta = meta.loc[meta[K].isin(keep)].copy()
        frame = features.merge(local_meta.rename(columns={"truth_sites": "true_position"}), on=K, validate="many_to_one")
        frame = frame.merge(scores, on=KEYS, validate="one_to_one").sort_values(KEYS).reset_index(drop=True)
        numeric_top = frame.native_score.eq(frame.groupby(K).native_score.transform("max"))
        calls = native_calls(evaluation, method)
        if calls is None:
            native = frame[numeric_top].groupby(K).site.agg(lambda sites: "|".join(sorted(sites, key=lambda site: int(site))))
        else:
            native = calls.reindex(local_meta[K]).dropna()
            frame = frame[frame[K].isin(set(native.index))].copy()
            local_meta = local_meta[local_meta[K].isin(set(native.index))].copy()
        original = outcomes(frame, frame.native_score, native)
        original_unique = original.unique
        for strategy, terms in strategies.items():
            terms = ["native_score", *terms]
            x = center(frame, terms)
            truth = frame.site.eq(frame.true_position.astype(str)).to_numpy()
            predictions = np.full(len(frame), np.nan)
            for dataset, group in frame.groupby("dataset"):
                for fold, test in group.groupby("fold"):
                    learn = frame.dataset.eq(dataset) & frame.fold.ne(fold)
                    weights = fit(x, truth, learn.to_numpy())
                    predictions[test.index] = (x[test.index] @ weights).round(12)
                    coefficients.extend(dict(method=method, strategy=strategy, dataset=dataset, fold=int(fold),
                                             feature=term, weight=float(weight)) for term, weight in zip(terms, weights))
            if not np.isfinite(predictions).all():
                raise RuntimeError(f"{method} {strategy} produced incomplete fold predictions")
            enhanced = outcomes(frame, predictions)
            result = local_meta.set_index(K).join(original.add_prefix("Original_")).join(enhanced.add_prefix("Enhanced_"))
            result = add_states(result.reset_index()).assign(method=method, strategy=strategy)
            pooled.append(result)
            for label, part in list(result.groupby("dataset")) + [("Macro average", result), ("Micro average", result)]:
                receipt = original_evaluation.summary(part, label, macro=(label == "Macro average"))
                by_dataset = part.groupby("dataset")[["Original_correct", "Enhanced_correct"]].sum()
                accuracy_rows.append(dict(method=method, strategy=strategy, **receipt,
                                          datasets_evaluated=len(by_dataset),
                                          datasets_improved=int((by_dataset.Enhanced_correct > by_dataset.Original_correct).sum())))
            print(method, strategy, int(original.correct.sum()), int(enhanced.correct.sum()), flush=True)
        _ = original_unique

    accuracy = pd.DataFrame(accuracy_rows)
    outcomes_all = pd.concat(pooled, ignore_index=True)
    transitions = (outcomes_all.groupby(["method", "strategy", "dataset", "original_state", "enhanced_state"])
                   .size().rename("n").reset_index())
    out = WORK / "evaluation"
    out.mkdir(exist_ok=True)
    accuracy.to_csv(out / "paired_accuracy.tsv", sep="\t", index=False)
    transitions.to_csv(out / "rescue_damage_transitions.tsv", sep="\t", index=False)
    outcomes_all.to_parquet(out / "paired_psm_outcomes.parquet", index=False)
    pd.DataFrame(coefficients).to_csv(out / "fold_coefficients.tsv", sep="\t", index=False)
    print(accuracy[accuracy.dataset.isin(["Macro average", "Micro average"])]
          [["method", "strategy", "dataset", "original_pct", "delta_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
