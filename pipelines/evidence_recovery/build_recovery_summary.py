"""Verify archived resolution transitions and export Figure 3F."""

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

import argparse
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

ROOT = DATA / "Figure3_Figure4_TP_Definitions"
SOURCE = ROOT / 'Figure3_Reconstructed'
COHORTS = {'PXD000138': 12194, 'PXD031171': 8956}
STRATEGIES = ('T', 'P', 'TP')
CORRECT, WRONG = 'Correctly resolved', 'Incorrectly resolved'
STATES = [CORRECT, WRONG, 'Partially resolved', 'Unresolved']
METRICS = ('newly_correct', 'lost_correct', 'net_correct_gain', 'change_in_incorrect')
EXPECTED = {
    'PXD000138': [(312, 139, 173, 328), (224, 96, 128, 69), (266, 68, 198, 107)],
    'PXD031171': [(549, 18, 531, -1), (458, 64, 394, 57), (520, 18, 502, -2)],
}
BLUE, PALE_BLUE, SLATE, ORANGE, GRAY = '#145A87', '#9AB5CF', '#525A68', '#BB5719', '#A8ADB3'


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def summarize():
    with tarfile.open(SOURCE / 'source_data.tar.gz', 'r:gz') as archive:
        with archive.extractfile('psm_transition_counts.tsv') as stream:
            transitions = pd.read_csv(stream, sep='\t')
        with archive.extractfile('psm_resolution.tsv') as stream:
            psms = pd.read_csv(stream, sep='\t')
    summary = pd.read_csv(SOURCE / 'analysis_summary.tsv', sep='\t')
    summary = summary[summary.analytical_unit.eq('PSM')].set_index(['dataset', 'strategy'])
    rows = []
    for dataset, n in COHORTS.items():
        cohort = psms[psms.dataset.eq(dataset) & psms.strategy.isin(('Baseline', *STRATEGIES))]
        state = cohort.pivot(index='psm_id', columns='strategy', values='state')
        verify(len(state) == n and state.isin(STATES).all().all(), f'{dataset}: invalid fixed cohort')
        verify((cohort.pair_edges == cohort.legal_candidates * (cohort.legal_candidates - 1) // 2).all(),
               f'{dataset}: incomplete candidate comparisons')
        resolved = cohort[cohort.state.isin([CORRECT, WRONG])]
        verify((~resolved.cycle & resolved.winner.notna()).all(), f'{dataset}: invalid resolved graph')
        correct_psms = resolved[resolved.state.eq(CORRECT)]
        verify(correct_psms.truth_beats.eq(correct_psms.legal_candidates - 1).all(),
               f'{dataset}: true candidate did not defeat every competitor')
        for strategy in ('Baseline', *STRATEGIES):
            key = (dataset, strategy)
            archived = (transitions[transitions.dataset.eq(dataset) & transitions.strategy.eq(strategy)]
                        .pivot(index='baseline', columns='expanded', values='count')
                        .reindex(index=STATES, columns=STATES))
            matrix = pd.crosstab(state.Baseline, state[strategy]).reindex(index=STATES, columns=STATES, fill_value=0)
            verify((archived.to_numpy() == matrix.to_numpy()).all(), f'{key}: transition mismatch')
            baseline, expanded = matrix.sum(axis=1), matrix.sum(axis=0)
            new = int(expanded[CORRECT] - matrix.loc[CORRECT, CORRECT])
            lost = int(baseline[CORRECT] - matrix.loc[CORRECT, CORRECT])
            net = new - lost
            wrong = int(expanded[WRONG] - baseline[WRONG])
            check = summary.loc[key]
            verify((n, new, lost, expanded[CORRECT], expanded[WRONG]) ==
                   (check.n, check.new_correct, check.lost_correct, check.correctly_resolved, check.incorrectly_resolved),
                   f'{key}: analysis summary mismatch')
            if strategy == 'Baseline':
                continue
            values = (new, lost, net, wrong)
            expected = EXPECTED[dataset][STRATEGIES.index(strategy)]
            if values != expected:
                print(f'{key}: calculated {values}; expected {expected}')
            row = dict(dataset=dataset, strategy=strategy, cohort_psms=n,
                       baseline_correct=int(baseline[CORRECT]), expanded_correct=int(expanded[CORRECT]),
                       baseline_incorrect=int(baseline[WRONG]), expanded_incorrect=int(expanded[WRONG]))
            for metric, value in zip(METRICS, values):
                row[metric] = value
                row[f'{metric}_pct_of_cohort'] = 100 * value / n
            rows.append(row)
    return pd.DataFrame(rows)


def plot(dataset, rows, output):
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'font.weight': 'normal',
                         'axes.labelweight': 'normal', 'axes.titleweight': 'normal',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.linewidth': .7, 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(6.25, 3.5))
        fig.subplots_adjust(left=.102, right=.971, top=.887, bottom=.266)
        ax.axvline(0, linestyle='--', linewidth=.8, color=GRAY, zorder=0)
        for y, row in enumerate(rows.itertuples(index=False)):
            newly, lost = row.newly_correct, -row.lost_correct
            ax.barh(y - .23, newly, color=BLUE, height=.23)
            ax.barh(y - .23, lost, color=PALE_BLUE, height=.23)
            ax.scatter(row.net_correct_gain, y + .08, marker='D', s=26, color=SLATE, zorder=3)
            ax.scatter(row.change_in_incorrect, y + .36, marker='o', s=34,
                       facecolors='white', edgecolors=ORANGE, linewidths=1.2, zorder=3)
            for value, position, sign, color, gap in (
                    (newly, y - .23, 1, BLUE, 4), (lost, y - .23, -1, SLATE, 4),
                    (row.net_correct_gain, y + .08, 1, SLATE, 6),
                    (row.change_in_incorrect, y + .36,
                     -1 if row.change_in_incorrect < 0 else 1, ORANGE, 6)):
                ax.annotate(f'{value:+,}'.replace('-', '\N{MINUS SIGN}'), (value, position),
                            xytext=(gap * sign, 0), textcoords='offset points', fontsize=8,
                            ha='left' if sign > 0 else 'right', va='center', color=color)
        ax.set(xlim=(-400, 1800), xticks=range(-400, 1801, 200), ylim=(2.58, -.47),
               yticks=range(3), yticklabels=STRATEGIES, xlabel='Change in number of PSMs', title=dataset)
        ax.tick_params(axis='y', length=0, pad=7)
        handles = [Patch(facecolor=BLUE, label='Newly correct'),
                   Line2D([], [], color=SLATE, marker='D', markersize=5, linestyle='none', label='Net correct gain'),
                   Patch(facecolor=PALE_BLUE, label='Lost correct'),
                   Line2D([], [], color=ORANGE, marker='o', markerfacecolor='white', markersize=5,
                          linestyle='none', label='Change in incorrect')]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .022),
                   frameon=False, ncol=2, fontsize=8, handlelength=1.5, columnspacing=1.55)
        for extension in ('pdf', 'png'):
            path = output / f'Fig3F_PSM_resolution_gain_{dataset}.{extension}'
            with path.open('xb') as stream:
                fig.savefig(stream, format=extension, dpi=600, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'Main_Figure3')
    output = parser.parse_args().output_dir
    rows = summarize()
    output.mkdir(parents=True, exist_ok=False)
    rows.to_csv(output / 'Fig3F_PSM_resolution_source.tsv', sep='\t', index=False, float_format='%.6f', mode='x')
    for dataset in COHORTS:
        plot(dataset, rows[rows.dataset.eq(dataset)], output)
    print(rows[['dataset', 'strategy', *METRICS]].to_string(index=False))


if __name__ == '__main__':
    main()
