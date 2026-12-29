"""Evaluate T-only, T+E-only, and T+P+E-only ranking on the frozen Figure 4 benchmark."""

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

import sys
sys.path.insert(0, str(CODE / "src/phosloc"))
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from phosloc.integration_common import CLUSTER, K, KEYS, ROOT, S, read, save
from pipelines.external_evaluation.validation.bootstrap_external_effects import Boot


DEST = 'publication_checks/feature_only'


def fit_and_call(candidates, terms, test_ids):
    values = candidates[terms].to_numpy(float)
    values -= candidates.groupby(K, sort=False)[terms].transform('mean').to_numpy()
    truth = candidates.site.astype(str).eq(candidates.true_position.astype(str)).to_numpy()
    train = candidates.fold.gt(0).to_numpy()
    assert np.isfinite(values).all()
    scale = values[train].std(axis=0)
    scale[scale < 1e-10] = 1
    fit = LogisticRegression(C=1, max_iter=1000).fit(values[train] / scale, truth[train])
    assert fit.n_iter_.max() < 1000
    test = candidates.fold.lt(0).to_numpy()
    scores = (values[test] @ (fit.coef_[0] / scale)).round(12)
    calls = candidates.loc[test, KEYS].assign(score=scores, true_candidate=truth[test])
    highest = calls.score.eq(calls.groupby(K).score.transform('max'))
    winners = calls[highest].groupby(K).agg(top_count=('site', 'size'),
                                           site=('site', 'first'), true_on_top=('true_candidate', 'any'))
    assert winners.index.is_unique and set(winners.index) == set(test_ids)
    winners = winners.loc[test_ids]
    unique = winners.top_count.eq(1)
    return winners.assign(prediction=winners.site.where(unique, ''), unique_call=unique,
                          correct=unique & winners.true_on_top).drop(columns=['site'])


def plot(results):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.titleweight': 'normal', 'figure.titleweight': 'normal',
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 4.8), sharex=True, layout='constrained')
    fig.suptitle('Localization accuracy using fragment evidence alone')
    colors = ['#71747C', '#2776A8', '#536E76', '#8556A5']
    for column, (dataset, dataset_rows) in enumerate(results.groupby('dataset')):
        for row, condition in enumerate(('Overall', 'G3')):
            ax = axes[row, column]
            data = dataset_rows[dataset_rows.condition.eq(condition)]
            bars = ax.barh(data.model, 100 * data.accuracy, color=colors, height=.64, zorder=2)
            ax.bar_label(bars, labels=[f'{value:.2%}' for value in data.accuracy], padding=4)
            ax.invert_yaxis()
            ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 20),
                   title=f'{dataset} | {condition} | n = {data.n.iloc[0]:,}')
            ax.grid(axis='x', alpha=.2, zorder=0)
    fig.supxlabel('Strict localization accuracy (%)')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(ROOT / DEST / f'feature_only_vs_best_native.{extension}', dpi=600)
    plt.close(fig)


def main():
    blocks = json.loads((ROOT / 'source_feature_definitions/blocks.json').read_text())
    theory = blocks['T'] + blocks['MT']
    experimental = blocks['E'] + blocks['ME']
    prediction_features = blocks['P_mass'] + blocks['P_intensity'] + blocks['MP']
    configs = {
        'T only': theory,
        'T+E only': theory + experimental,
        'T+P+E only': theory + prediction_features + experimental,
    }
    columns = KEYS + ['dataset', 'fold', 'true_position', CLUSTER] + configs['T+P+E only']
    candidates = read(ROOT / 'source_feature_definitions/candidate_features.parquet', columns=columns)
    states = read(ROOT / 'source_condition_interactions/conditions.parquet').query("partition == 'held_out'")
    selected = pd.read_csv(ROOT / 'publication_checks/native_accuracy_selection.csv').query('selected')
    native = read(S / 'original.parquet').query("partition == 'held_out'")
    rows, comparisons, saved_calls = [], [], []
    for dataset, frame in candidates.groupby('dataset'):
        frame = frame.sort_values(KEYS)
        assert not frame.duplicated(KEYS).any() and frame.groupby(CLUSTER).fold.nunique().eq(1).all()
        cohort = states[states.dataset.eq(dataset)].sort_values(K).set_index(K)
        reference = selected.loc[selected.dataset.eq(dataset), 'method'].item()
        reference_rows = native[native.dataset.eq(dataset) & native.method.eq(reference)].set_index(K)
        assert reference_rows.index.is_unique and set(reference_rows.index) == set(cohort.index)
        reference_rows = reference_rows.loc[cohort.index]
        for column in [CLUSTER, 'group', 'true_position', 'candidate_sites']:
            assert reference_rows[column].astype(str).equals(cohort[column].astype(str)), column
        test = frame[frame.fold.lt(0)]
        for psm_id, sites in test.groupby(K).site:
            assert set(sites.astype(str)) == set(cohort.at[psm_id, 'candidate_sites'].split(';'))
        calls = {reference: reference_rows.correct.to_numpy(bool)}
        unique_calls = {reference: reference_rows.unique_call.to_numpy(bool)}
        for label, terms in configs.items():
            prediction = fit_and_call(frame, terms, cohort.index)
            saved_calls.append(prediction.assign(dataset=dataset, model=label).reset_index())
            calls[label] = prediction.correct.to_numpy(bool)
            unique_calls[label] = prediction.unique_call.to_numpy(bool)
        boot = Boot(cohort)
        masks = {'Overall': np.ones(len(cohort), bool)}
        masks.update({group: cohort.group.eq(group).to_numpy() for group in ('G1', 'G2', 'G3', 'G4')})
        for condition, mask in masks.items():
            shared = dict(dataset=dataset, condition=condition, n=int(mask.sum()),
                          clusters=cohort.loc[mask, CLUSTER].nunique())
            for model, correct in calls.items():
                rows.append(dict(**shared, model=model, correct=int(correct[mask].sum()),
                                 unresolved=int((mask & ~unique_calls[model]).sum()),
                                 accuracy=correct[mask].mean()))
            contrasts = [
                (reference, 'T only'),
                (reference, 'T+E only'),
                ('T only', 'T+E only'),
                (reference, 'T+P+E only'),
                ('T+E only', 'T+P+E only'),
            ]
            for baseline, model in contrasts:
                before, after = calls[baseline], calls[model]
                change, interval, _ = boot.calc(after.astype(int) - before, mask)
                rescue = int((mask & ~before & after).sum())
                damage = int((mask & before & ~after).sum())
                assert np.isclose(change[0] * mask.sum(), rescue - damage)
                comparisons.append(dict(**shared, reference=baseline, model=model, gain=change[0],
                                        gain_lo=interval[0, 0], gain_hi=interval[1, 0],
                                        rescue=rescue, damage=damage))
    (ROOT / DEST).mkdir(exist_ok=True)
    result = pd.DataFrame(rows)
    save(result, f'{DEST}/accuracy.csv')
    save(pd.DataFrame(comparisons), f'{DEST}/paired_comparisons.csv')
    pd.concat(saved_calls, ignore_index=True).to_parquet(ROOT / DEST / 'held_out_calls.parquet', index=False)
    (ROOT / DEST / 'model_features.json').write_text(json.dumps(configs, indent=2) + '\n')
    plot(result)


if __name__ == '__main__':
    main()
