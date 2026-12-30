"""Render the evidence-validation and observed-evidence error panels."""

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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

OUT = DATA / "results/pairwise_diagnostic_information_v1/figure2_ef"
BASE = OUT.parent
RELIABLE = BASE / 'figure2_def/reliable_direction'
DATASETS = ['PXD000138', 'PXD031171']
METHODS = ['PhosphoRS', 'AScorePro', 'PTMProphet', 'LuciPHOr2', 'DeepFLR',
           'DeepMS2-phospho', 'PhosSight', 'DeepRescore2', 'MaxQuant']
COLORS = ['#A8ADB3', '#D7E4EF', '#BB5719', '#145A87']
CLASSES = ['No observed SDIs', 'Insufficient or ambiguous',
           'Alternative-supported', 'True-supported']


def strict(frame):
    return (frame['confident_vote'] & frame['winner_intensity'].ge(3 * frame['loser_intensity'])
            & frame['margin_TIC'].ge(1))


def validation_table():
    pairs = pd.read_parquet(RELIABLE / 'heldout_candidate_pairs.parquet')
    old_validation = pd.read_csv(RELIABLE / 'family_heldout_validation.tsv', sep='\t')
    assert not pairs.duplicated(['dataset', 'psm_id', 'isomer_pair_id']).any()
    records = []
    for dataset, subset in pairs.groupby('dataset'):
        settings = [('Original', 0, subset['confident_vote'])]
        for margin in [.25, .5, 1, 2, 4, 8, 16]:
            settings.append(('Margin sweep', margin, subset['confident_vote'] & subset['margin_TIC'].ge(margin)))
        settings.append(('Stricter', 1, strict(subset)))
        for rule, margin, passed in settings:
            for fold, test in subset.groupby('fold'):
                winners = test.loc[passed.loc[test.index], 'winner_true']
                records.append((dataset, fold, rule, margin, len(test), len(winners), int(winners.sum())))
    fold = pd.DataFrame(records, columns=['dataset', 'fold', 'rule', 'min_margin_TIC',
                                         'all_candidate_pairs', 'called_pairs', 'correct_pairs'])
    fold['coverage'] = fold['called_pairs'] / fold['all_candidate_pairs']
    fold['accuracy'] = fold['correct_pairs'] / fold['called_pairs']
    original = fold[fold.rule.eq('Original')].merge(old_validation, on=['dataset', 'fold'], validate='1:1')
    assert original['called_pairs'].eq(original['test_selected']).all()
    assert original['correct_pairs'].eq(original['test_correct']).all()
    fold.to_csv(OUT / 'E2_accuracy_coverage_by_fold.tsv', sep='\t', index=False)
    overall = fold.groupby(['dataset', 'rule', 'min_margin_TIC'], sort=False)[
        ['all_candidate_pairs', 'called_pairs', 'correct_pairs']].sum().reset_index()
    overall['coverage'] = overall['called_pairs'] / overall['all_candidate_pairs']
    overall['accuracy'] = overall['correct_pairs'] / overall['called_pairs']
    overall.to_csv(OUT / 'E2_accuracy_coverage.tsv', sep='\t', index=False)
    return overall


def error_tables():
    keys = ['dataset', 'Method', 'psm_id', 'isomer_pair_id']
    error_rows = pd.read_csv(BASE / 'figure2_error_pairs.tsv.gz', sep='\t', usecols=[
        'Dataset', 'Method', 'PSM_ID', 'Candidate_pair_ID', 'Observed_SDI_count']).rename(columns={
        'Dataset': 'dataset', 'PSM_ID': 'psm_id', 'Candidate_pair_ID': 'isomer_pair_id'})
    votes = pd.read_csv(RELIABLE / 'error_pairs_scored.tsv.gz', sep='\t', usecols=keys + [
        'confident_vote', 'winner_true', 'winner_intensity', 'loser_intensity', 'margin_TIC'])
    scored = error_rows.merge(votes, on=keys, how='left', validate='1:1')
    observed = scored['Observed_SDI_count'].gt(0)
    assert scored['confident_vote'].notna().eq(observed).all()
    detected = scored.loc[observed].copy()
    for column in ['confident_vote', 'winner_true']:
        detected[column] = detected[column].astype(bool)
    scored['category'] = CLASSES[0]
    scored.loc[observed, 'category'] = np.select([
        detected['confident_vote'] & detected['winner_true'],
        detected['confident_vote'] & ~detected['winner_true']],
        [CLASSES[3], CLASSES[2]], default=CLASSES[1])
    scored['stricter_true_supported'] = False
    scored.loc[observed, 'stricter_true_supported'] = strict(detected) & detected['winner_true']
    scored[keys + ['Observed_SDI_count', 'category', 'stricter_true_supported']].to_csv(
        OUT / 'F_error_pairs_classified.tsv.gz', sep='\t', index=False)
    reference = pd.read_csv(BASE / 'method_error_counts.tsv', sep='\t').rename(columns={'method': 'Method'})
    denominators = reference.set_index(['dataset', 'Method'])[['wrong_total', 'valid_unique', 'cohort_psms']]
    index = pd.MultiIndex.from_product([DATASETS, METHODS, CLASSES], names=['dataset', 'Method', 'category'])
    counts = (scored.groupby(['dataset', 'Method', 'category']).size().reindex(index, fill_value=0)
              .rename('n').reset_index().merge(denominators.reset_index(), on=['dataset', 'Method'], validate='m:1'))
    assert counts.groupby(['dataset', 'Method']).n.sum().eq(denominators.wrong_total).all()
    counts['percent_of_errors'] = 100 * counts['n'] / counts['wrong_total']
    counts['percent_of_evaluable_PSMs'] = 100 * counts['n'] / counts['valid_unique']
    counts.to_csv(OUT / 'F_method_counts.tsv', sep='\t', index=False)
    pooled = counts.groupby(['dataset', 'category'], sort=False)['n'].sum().reset_index()
    pooled['wrong_total'] = pooled.groupby('dataset')['n'].transform('sum')
    pooled['percent_of_errors'] = 100 * pooled['n'] / pooled['wrong_total']
    pooled.to_csv(OUT / 'F_dataset_counts.tsv', sep='\t', index=False)
    summary = scored.assign(original_true=scored.category.eq(CLASSES[3])).groupby('dataset').agg(
        original=('original_true', 'sum'), stricter=('stricter_true_supported', 'sum'), errors=('psm_id','size'))
    assert summary.loc[DATASETS, 'original'].tolist() == [16187, 8500]
    assert summary.loc[DATASETS, 'stricter'].tolist() == [13226, 5264]
    summary['original_percent_of_errors'] = 100 * summary['original'] / summary['errors']
    summary['stricter_percent_of_errors'] = 100 * summary['stricter'] / summary['errors']
    summary['stricter_percent_retained'] = 100 * summary['stricter'] / summary['original']
    summary.to_csv(OUT / 'E3_threshold_sensitivity.tsv', sep='\t')
    return counts, summary


def draw_e(fig, grid, validation, sensitivity):
    workflow = fig.add_subplot(grid[0, 0]); workflow.axis('off')
    workflow.set_title('E1  Evidence filtering', loc='left', weight='bold')
    steps = ['Observed diagnostic peaks', '|Mass error| ≤ 10 ppm', 'Peak intensity ≥ 0.1% TIC',
             'Winner supported by ≥ 2 cleavages', 'Winner intensity ≥ 2 × loser intensity']
    for i, label in enumerate(steps):
        y = .88 - i * .19
        workflow.text(.50, y, label, ha='center', va='center', fontsize=8.5, transform=workflow.transAxes,
                      bbox={'boxstyle':'round,pad=.36', 'facecolor':'#E9F2F8', 'edgecolor':'#99B4C8'})
        if i < len(steps) - 1:
            workflow.annotate('', xy=(.50, y - .134), xytext=(.50, y - .060), xycoords='axes fraction',
                              arrowprops={'arrowstyle':'->', 'color':'#5D7181', 'lw':.8})
    curve = fig.add_subplot(grid[0, 1])
    curve.set_title('E2  Held-out accuracy and coverage', loc='left', weight='bold')
    series = [(DATASETS[0], '#145A87', 'o'), (DATASETS[1], '#A44420', 's')]
    for dataset, color, marker in series:
        rows = validation[validation.dataset.eq(dataset)]
        path = rows[rows.rule.ne('Stricter')].sort_values('coverage')
        curve.plot(path.coverage, path.accuracy, color=color, lw=1.2, marker=marker, ms=3, label=dataset)
        original = rows[rows.rule.eq('Original')].iloc[0]
        tighter = rows[rows.rule.eq('Stricter')].iloc[0]
        curve.scatter(original.coverage, original.accuracy, marker=marker, color=color, s=45, zorder=3)
        curve.scatter(tighter.coverage, tighter.accuracy, marker=marker, facecolors='white', edgecolors=color, s=45, zorder=3)
    curve.set(xlim=(0, .82), xlabel='All candidate pairs with a call', ylabel='Correct among called pairs')
    curve.set_ylim(np.floor(validation.accuracy.min() * 1000) / 1000 - .0004, 1.0004)
    curve.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    curve.legend(loc='lower left', frameon=False, fontsize=8)
    curve.text(.98, .02, 'Open marker · stricter rule', ha='right', va='bottom', transform=curve.transAxes, fontsize=7)
    ax = fig.add_subplot(grid[0, 2])
    ax.set_title('E3  Threshold sensitivity', loc='left', weight='bold')
    for i, dataset in enumerate(DATASETS):
        row = sensitivity.loc[dataset]
        for y, rule, color in [(3 - i * 2.5, 'original', COLORS[3]), (2 - i * 2.5, 'stricter', '#88ACC6')]:
            ax.barh(y, row[rule], color=color, height=.62)
            ax.text(row[rule]+320, y, f'{int(row[rule]):,}', va='center', fontsize=8)
    ax.set(xlim=(0, 18700), ylim=(-1.0, 3.55), xlabel='Reference-supported errors', yticks=[2.5, 0], yticklabels=DATASETS)
    ax.set_xticks([0, 5000, 10000, 15000], ['0', '5k', '10k', '15k'])
    ax.legend(handles=[Patch(color=COLORS[3], label='Original'), Patch(color='#88ACC6', label='Stricter')],
              frameon=False, loc='lower right', fontsize=8)


def draw_f(fig, spec, counts):
    nested = spec.subgridspec(2, 2, height_ratios=[1, .10])
    for col, dataset in enumerate(DATASETS):
        ax = fig.add_subplot(nested[0, col])
        rows = counts[counts.dataset.eq(dataset)]
        fraction = rows.pivot(index='Method', columns='category', values='percent_of_errors').loc[METHODS]
        labels = rows[rows.category.eq(CLASSES[3])].set_index('Method').loc[METHODS]
        y = np.arange(len(METHODS)); left = np.zeros(len(y))
        for category, color in zip(CLASSES, COLORS):
            width = fraction[category].to_numpy()
            ax.barh(y, width, left=left, height=.67, color=color, linewidth=.45, edgecolor='white')
            left += width
        for i, (_, row) in enumerate(labels.iterrows()):
            ax.text(103, i, f"{row['n']:,} / {row['wrong_total']:,}", va='center', fontsize=8)
            ax.text(133, i, f"{row['percent_of_evaluable_PSMs']:.2f}%", va='center', fontsize=8)
        ax.text(103, -0.68, 'True / errors', va='bottom', fontsize=7.6, weight='bold')
        ax.text(133, -0.68, '% evaluable', va='bottom', fontsize=7.6, weight='bold')
        ax.set(xlim=(0, 155), ylim=(8.55, -1.04), yticks=y, yticklabels=METHODS, xlabel='Share of unique Top-1 errors')
        ax.set_xticks([0,25,50,75,100]); ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines['bottom'].set_bounds(0, 100)
        ax.set_title(f'F  Localization failures  |  {dataset}', loc='left', weight='bold')
    legend = fig.add_subplot(nested[1, :]); legend.axis('off')
    legend.legend(handles=[Patch(facecolor=color, label=('Reference-supported' if category == 'True-supported' else category)) for category, color in zip(CLASSES, COLORS)],
                  loc='center', ncol=4, frameon=False, fontsize=9)


def main():
    validation = validation_table()
    counts, sensitivity = error_tables()
    print(counts[counts.category.eq('True-supported')][['dataset','Method','n','percent_of_errors','percent_of_evaluable_PSMs']].to_string(index=False))
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42})
    fig = plt.figure(figsize=(13.8, 7.2), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.40], hspace=.16)
    draw_e(fig, grid, validation, sensitivity)
    draw_f(fig, grid[1, :], counts)
    for extension in ['pdf', 'png']:
        fig.savefig(OUT / f'Figure2_EF.{extension}', dpi=350)
    print(validation[validation.rule.isin(['Original', 'Stricter'])].to_string(index=False))
    print(sensitivity.to_string())


if __name__ == '__main__':
    main()
