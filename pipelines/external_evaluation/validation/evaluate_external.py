#!/usr/bin/env python3
"""Fit Prosit-PTM T/P/TP on the archived Figure 5 folds and append the results."""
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
import sys
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd

ROOT = DATA
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / 'pipelines/external_evaluation/validation'))
from pipelines.external_evaluation.validation.freeze_external_model import K, center, fit, outcomes  # noqa: E402

spec = importlib.util.spec_from_file_location('figure5_evaluate', CODE / 'pipelines/external_evaluation/validation/evaluate_external_datasets.py')
original_evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original_evaluation)

STRATEGIES = ('T', 'P', 'TP')
DATASETS = ['PXD007058', 'PXD014525', 'PXD028601', 'PXD008707', 'PXD013210', 'PXD000759']


def add_states(frame):
    truth_in_top = [str(truth) in str(top).split('|') for truth, top in zip(frame.truth_sites, frame.Original_top_set)]
    frame['original_state'] = np.select(
        [frame.Original_correct, frame.Original_unique, truth_in_top],
        ['Correct unique', 'Wrong unique', 'Top tie includes truth'], default='Top tie excludes truth')
    frame['enhanced_state'] = np.select(
        [frame.Enhanced_correct, frame.Enhanced_unique], ['Correct unique', 'Wrong unique'], default='Top tie')
    return frame


def main() -> None:
    definitions = json.loads((ROOT / 'results/manuscript_figures/main/Figure4_Condition_Dependent_Information_Utilization/source_feature_definitions/blocks.json').read_text())
    strategies = {
        'T': definitions['T'] + definitions['MT'],
        'P': definitions['P_mass'] + definitions['P_intensity'] + definitions['MP'],
    }
    strategies['TP'] = strategies['T'] + strategies['P']
    features = pd.read_parquet(ROOT / 'Figure5_Final/external_T_features.parquet').merge(
        pd.read_parquet(ROOT / 'Figure5_Reproducibility/external_P_features.parquet'),
        on=[K, 'site'], validate='one_to_one')
    features['site'] = features.site.astype(str)
    folds = pd.read_csv(ROOT / 'Figure5_Reproducibility/psm_folds.tsv', sep='\t')
    scores = pd.read_parquet(WORK / 'prosit_candidate_scores.parquet')
    scores['site'] = scores.site.astype(str)
    base = features.merge(folds.rename(columns={'truth_sites': 'true_position'}), on=[K], validate='many_to_one')
    base = base[base[K].isin(set(folds[K]))].copy()
    frame = base.merge(scores, on=[K, 'site'], validate='one_to_one').sort_values([K, 'site']).reset_index(drop=True)
    assert frame[K].nunique() == 7106 and len(frame) == len(base)

    numeric_top = frame.native_score.eq(frame.groupby(K).native_score.transform('max'))
    native_calls = frame[numeric_top].groupby(K).site.agg(lambda sites: '|'.join(sorted(sites, key=lambda s: int(s))))
    original = outcomes(frame, frame.native_score, native_calls)
    rows, coefficients, pooled = [], [], []
    cv_meta = folds.set_index(K)
    for strategy, terms in strategies.items():
        terms = ['native_score', *terms]
        x = center(frame, terms)
        truth = frame.site.eq(frame.true_position.astype(str)).to_numpy()
        predictions = np.full(len(frame), np.nan)
        for dataset, group in frame.groupby('dataset'):
            for fold, test in group.groupby('fold'):
                learn = frame.dataset.eq(dataset) & frame.fold.ne(fold)
                weights = fit(x, truth, learn.to_numpy())
                predictions[test.index] = (x[test.index] @ weights).round(12)
                coefficients.extend(dict(method='Prosit-PTM', strategy=strategy, dataset=dataset, fold=int(fold),
                                         feature=term, weight=float(weight)) for term, weight in zip(terms, weights))
        assert np.isfinite(predictions).all()
        enhanced = outcomes(frame, predictions)
        result = cv_meta.join(original.add_prefix('Original_')).join(enhanced.add_prefix('Enhanced_'))
        result = add_states(result).assign(method='Prosit-PTM', strategy=strategy)
        pooled.append(result.reset_index())
        for label, part in list(result.groupby('dataset')) + [('Macro average', result), ('Micro average', result)]:
            receipt = original_evaluation.summary(part, label, macro=(label == 'Macro average'))
            by_dataset = part.groupby('dataset')[['Original_correct', 'Enhanced_correct']].sum()
            rows.append(dict(method='Prosit-PTM', strategy=strategy, **receipt,
                             datasets_evaluated=len(by_dataset),
                             datasets_improved=int((by_dataset.Enhanced_correct > by_dataset.Original_correct).sum())))
        print(strategy, int(original.correct.sum()), flush=True)

    prosit_accuracy = pd.DataFrame(rows)
    prosit_outcomes = pd.concat(pooled, ignore_index=True)
    archived_accuracy = pd.read_csv(ROOT / 'Figure5_Reproducibility/paired_accuracy.tsv', sep='\t')
    archived_outcomes = pd.read_parquet(ROOT / 'Figure5_Reproducibility/paired_psm_outcomes.parquet')
    archived_transitions = pd.read_csv(ROOT / 'Figure5_Reproducibility/rescue_damage_transitions.tsv', sep='\t')
    transitions = (prosit_outcomes.groupby(['method', 'strategy', 'dataset', 'original_state', 'enhanced_state'])
                   .size().rename('n').reset_index())
    accuracy = pd.concat([archived_accuracy, prosit_accuracy], ignore_index=True)
    for column in ('truth_sites',):
        archived_outcomes[column] = archived_outcomes[column].astype(str)
        prosit_outcomes[column] = prosit_outcomes[column].astype(str)
    outcomes_all = pd.concat([archived_outcomes, prosit_outcomes], ignore_index=True)
    transitions_all = pd.concat([archived_transitions, transitions], ignore_index=True)
    out = WORK / 'evaluation'
    out.mkdir(exist_ok=True)
    accuracy.to_csv(out / 'paired_accuracy.tsv', sep='\t', index=False)
    transitions_all.to_csv(out / 'rescue_damage_transitions.tsv', sep='\t', index=False)
    outcomes_all.to_parquet(out / 'paired_psm_outcomes.parquet', index=False)
    pd.DataFrame(coefficients).to_csv(out / 'prosit_fold_coefficients.tsv', sep='\t', index=False)
    print(prosit_accuracy[prosit_accuracy.dataset.isin(['Macro average', 'Micro average'])]
          [['strategy', 'dataset', 'original_pct', 'delta_pp']].to_string(index=False))


if __name__ == '__main__':
    main()
