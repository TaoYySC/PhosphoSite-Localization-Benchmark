"""Summarize and plot Figure 3E1 from the verified assignment replay."""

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

from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

OUT = DATA / "Figure3_Figure4_TP_Definitions/Figure3_E1_With_Baseline"
ROOT = DATA / "Figure3_Figure4_TP_Definitions"
ARCHIVE = ROOT / 'Figure3_Reconstructed/source_data.tar.gz'
KEY = ['dataset', 'psm_id', 'isomer_pair_id']
STRATEGIES = ['T', 'P', 'TP']
STATES = {0: 'No observed SDIs', 1: 'Insufficient / ambiguous',
          3: 'Alternative-supported', 2: 'True-supported'}
OUTCOMES = {0: 'Uncalled', 1: 'Uncalled', 2: 'Correct', 3: 'Incorrect'}
CATEGORIES = ['Correct', 'Incorrect', 'Uncalled']
COLORS = ['#145A87', '#BB5719', '#D8DCE0']
SCOPES = {'Complete expanded evidence': 'post_expansion_outcome',
          'Newly recovered evidence alone': 'new_evidence_only_outcome'}
EXPECTED = {}  # filled from the extended cohort in main()


def read_member(archive, name):
    with archive.extractfile(name) as stream:
        if name.endswith('.parquet'):
            return pd.read_parquet(BytesIO(stream.read()))
        return pd.read_csv(stream, sep='\t')


def states_from_scores(count, true_sum, alt_sum, true_cuts, alt_cuts):
    alternative_wins = alt_sum > true_sum
    winner = np.maximum(true_sum, alt_sum)
    loser = np.minimum(true_sum, alt_sum)
    cuts = np.where(alternative_wins, alt_cuts, true_cuts)
    called = (winner > loser) & (winner >= 2 * loser) & (cuts >= 2)
    return np.where(count == 0, 0, np.where(called, 2 + alternative_wins, 1))


def validate_assignments(metrics, trace):
    assignment_key = KEY + ['strategy', 'peak_id']
    assert not trace.duplicated(assignment_key).any()
    selected = trace[trace.ion.notna()]
    reference_key = KEY + ['strategy']
    metrics = metrics.set_index(reference_key, verify_integrity=True)
    for new_only in [False, True]:
        current = selected[selected.baseline_ion.isna()] if new_only else selected
        eligible = current[current.ppm.abs().le(10) & current.TIC_percent.ge(.1)]
        cuts = eligible.groupby(reference_key + ['side', 'cleavage']).TIC_percent.max()
        scores = cuts.groupby(level=reference_key + ['side']).agg(['sum', 'size'])
        true = scores.xs(0, level='side').reindex(metrics.index, fill_value=0)
        alt = scores.xs(1, level='side').reindex(metrics.index, fill_value=0)
        prefix = 'new_' if new_only else ''
        count = current.groupby(reference_key).size().reindex(metrics.index, fill_value=0)
        np.testing.assert_array_equal(count, metrics['peak_gained' if new_only else 'observed'])
        for label, observed in [('true', true), ('alt', alt)]:
            np.testing.assert_allclose(observed['sum'], metrics[f'{prefix}{label}_intensity'], rtol=1e-12)
            np.testing.assert_array_equal(observed['size'], metrics[f'{prefix}{label}_cuts'])
        # The archived summation order determines exact intensity ties.
        state = states_from_scores(count, metrics[f'{prefix}true_intensity'],
                                  metrics[f'{prefix}alt_intensity'], true['size'], alt['size'])
        np.testing.assert_array_equal(state, metrics[f'{prefix}state'])
    lost = trace[trace.ion.isna() & trace.baseline_ion.notna()].groupby(reference_key).size()
    np.testing.assert_array_equal(lost.reindex(metrics.index, fill_value=0), metrics.peak_lost)


def outcome_stats(category):
    counts = category.value_counts().reindex(CATEGORIES, fill_value=0)
    correct, incorrect, uncalled = map(int, counts)
    total = len(category)
    assert correct + incorrect + uncalled == total
    called = correct + incorrect
    percentages = counts.to_numpy() / total * 100
    assert np.isclose(percentages.sum(), 100)
    return dict(total_candidate_pairs=total, correct=correct, incorrect=incorrect,
                uncalled=uncalled, correct_pct=percentages[0], incorrect_pct=percentages[1],
                uncalled_pct=percentages[2], accuracy_pct=100 * correct / called if called else np.nan,
                coverage_pct=100 * called / total)


def plot(dataset, scope, table):
    main = scope == 'Complete expanded evidence'
    prefix = ('Main_Figure3/Fig3E1_recovery_outcomes_by_baseline_state' if main else
              'Supplementary_Figure3/FigS3E1_new_evidence_reliability_by_baseline_state')
    labels = ['Baseline', *STRATEGIES] if main else [f'{s} new only' for s in STRATEGIES]
    group_size = len(labels)
    fig, ax = plt.subplots(figsize=(7.55, 7.85 if main else 6.5))
    fig.subplots_adjust(left=.175, right=.95 if main else .765, bottom=.14, top=.925)
    y = np.arange(len(table)) + np.repeat(np.arange(len(STATES)) * .95, group_size)
    start = np.zeros(len(y))
    for category, color in zip(CATEGORIES, COLORS):
        widths = table[f'{category.lower()}_pct'].to_numpy()
        ax.barh(y, widths, left=start, color=color, height=.65, label=category)
        for pos, x, width in zip(y, start, widths):
            if width >= 9:
                ax.text(x + width/2, pos, f'{width:.1f}%', ha='center', va='center',
                        fontsize=8, color='#24272A' if category == 'Uncalled' else 'white')
        start += widths
    for index, label in enumerate(STATES.values()):
        size = table.iloc[group_size*index].total_candidate_pairs
        ax.text(0, y[group_size*index]-.83, f'{label} (n = {size:,})', va='center')
    if not main:
        transform = ax.get_yaxis_transform()
        for x, heading, values in [(1.10, 'Accuracy (%)', table.accuracy_pct),
                                   (1.30, 'Coverage (%)', table.coverage_pct)]:
            ax.text(x, -.83, heading, transform=transform, ha='center', va='center', fontsize=8)
            for pos, value in zip(y, values):
                label = f'{value:.1f}' if pd.notna(value) else 'NA'
                ax.text(x, pos, label, transform=transform, ha='center', va='center', fontsize=8)
    ax.set(title=dataset, xlabel='Candidate pairs (%)', xlim=(0, 100),
           ylim=(y[-1]+.63, -1.35), xticks=[0,25,50,75,100], yticks=y, yticklabels=labels*len(STATES))
    ax.tick_params(axis='y', length=0)
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.115), ncol=3, frameon=False)
    target = OUT / f'{prefix}_{dataset}'
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target.with_suffix('.pdf'), facecolor='white')
    fig.savefig(target.with_suffix('.png'), dpi=600, facecolor='white')
    plt.close(fig)
    assert len(subprocess.check_output(['pdfimages','-list',target.with_suffix('.pdf')], text=True).splitlines()) == 2
    with Image.open(target.with_suffix('.png')) as image:
        assert all(abs(dpi - 600) < .1 for dpi in image.info['dpi'])


def write_report(results, summary, uncalled):
    def table(frame, group_col):
        header = ['Dataset','Scope',group_col,'Strategy','N','Correct','Incorrect','Uncalled','Correct %','Incorrect %','Uncalled %','Accuracy %','Coverage %']
        lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
        for row in frame.to_dict('records'):
            fields = [row['dataset'], row['evidence_scope'], row[group_col], row['strategy']]
            fields += [f'{row[k]:,}' for k in ['total_candidate_pairs','correct','incorrect','uncalled']]
            fields += [f'{row[k]:.2f}' if pd.notna(row[k]) else 'NA' for k in ['correct_pct','incorrect_pct','uncalled_pct','accuracy_pct','coverage_pct']]
            lines.append('| ' + ' | '.join(fields) + ' |')
        return '\n'.join(lines)

    lines = ['# Figure 3E1 execution report', '',
             'The analysis pairs independently established true sites with legal alternatives in the same experimental PSM.', '',
             '| Dataset | PSMs | No observed SDIs | Insufficient / ambiguous | Alternative-supported | True-supported |',
             '|---|---:|---:|---:|---:|---:|']
    for dataset, (n, psms, sizes, _) in EXPECTED.items():
        lines.append('| ' + ' | '.join([dataset] + [f'{count:,}' for count in [psms, *sizes]]) + ' |')
    lines.extend(['', '## Stratified outcomes', '', table(summary,'baseline_evidence_state'), '',
                  'Within Alternative-supported rows, Correct % measures correction. Within True-supported rows, Correct % measures retention, Incorrect % measures reversal, and Uncalled % measures loss of a directional call. The disruption rate is the sum of reversal and loss of call.', '',
                  '## Previously uncalled candidate pairs', '', table(uncalled,'baseline_evidence_state'), '',
                  '## Interpretation', ''])
    for dataset in EXPECTED:
        rows = uncalled.query('dataset == @dataset and evidence_scope == "Complete expanded evidence"')
        new = uncalled.query('dataset == @dataset and evidence_scope == "Newly recovered evidence alone"').set_index('strategy')
        for r in rows.itertuples():
            subset = summary.query('dataset == @dataset and evidence_scope == @r.evidence_scope and strategy == @r.strategy').set_index('baseline_evidence_state')
            alt = subset.loc['Alternative-supported']; true = subset.loc['True-supported']; recovered = new.loc[r.strategy]
            lines.append(f'- {dataset}, {r.strategy}. Among {r.total_candidate_pairs:,} previously uncalled pairs, {r.correct:,} ({r.correct_pct:.2f}%) became correct and {r.incorrect:,} ({r.incorrect_pct:.2f}%) became incorrect. New evidence alone yields {recovered.correct:,} correct and {recovered.incorrect:,} incorrect calls in that group. Complete evidence corrects {alt.correct}/{alt.total_candidate_pairs} ({alt.correct_pct:.2f}%) previously alternative-supported pairs and retains {true.correct:,}/{true.total_candidate_pairs:,} ({true.correct_pct:.2f}%) previously true-supported pairs. Disruption affects {true.incorrect+true.uncalled:,} previously true-supported pairs ({true.incorrect_pct+true.uncalled_pct:.2f}%).')
    lines.extend(['', 'T has the largest number of correct calls among previously uncalled pairs in both datasets. PXD031171 shows higher correct recovery fractions than PXD000138 for each strategy. In PXD000138, T also has the largest number of incorrect calls in this group. In PXD031171, T and TP yield the same number of incorrect calls in this group.', '',
                  '## Validation and scope', '',
                  'The archived assignment traces implement the original matching, original spectrum TIC, specificity filtering, and physical-peak deduplication. This build verifies the saved scores by applying the 10 ppm and 0.1% TIC filters and the maximum-per-side-and-cleavage rule to those traces. It checks the resulting direction with the archived symmetric decision rule. The baseline and expanded cohorts share the same pair keys. Expanded and new-only aggregates reconcile with the original archived summaries. All percentages are descriptive. The alternative-supported strata have 46 and 89 pairs, and the fixed prediction-available cohorts delimit interpretation. An uncalled pair lacks a directional call under the evaluated representation and rule. Outcomes describe pairwise diagnostic evidence.', '',
                  'Run `python Figure3_E1_With_Baseline/build.py` with the project phosloc environment. The candidate-pair Parquet and summary TSV accompany the main and supplementary PDF and PNG figures.'])
    (OUT/'execution_report.md').write_text('\n'.join(lines)+'\n')


def main():
    with tarfile.open(ARCHIVE) as archive:
        metrics = read_member(archive,'pair_metrics.parquet')
        trace = read_member(archive,'assignment_trace.parquet')
        new_ref = read_member(archive,'new_evidence_evaluation.tsv').query('cohort == "New evidence alone"')
        complete_ref = read_member(archive,'accuracy_coverage_grid.tsv').query('operating_point == "Original"')
    validate_assignments(metrics, trace)
    baseline = metrics.query('strategy == "Baseline"')[KEY + ['state','observed']].rename(columns={'state':'baseline_state','observed':'baseline_observed_sdi_count'})
    assert not baseline.duplicated(KEY).any()
    for dataset in ['PXD000138', 'PXD031171']:
        base = baseline[baseline.dataset.eq(dataset)]
        EXPECTED[dataset] = (len(base), base.psm_id.nunique(), [int(base.baseline_state.eq(s).sum()) for s in STATES],
                             [tuple(int(complete_ref[complete_ref.dataset.eq(dataset) & complete_ref.strategy.eq(s)].iloc[0][k])
                                    for k in ['correct', 'incorrect', 'uncalled']) for s in STRATEGIES])
    annotated = metrics[metrics.strategy.isin(STRATEGIES)].merge(baseline, on=KEY, validate='m:1')
    assert not annotated.duplicated(KEY+['strategy']).any()
    assert annotated.groupby('strategy').size().reindex(STRATEGIES).eq(len(baseline)).all()
    assert (annotated.observed - annotated.baseline_observed_sdi_count).eq(annotated.peak_gained - annotated.peak_lost).all()
    annotated['baseline_evidence_state'] = annotated.baseline_state.map(STATES)
    annotated['post_expansion_outcome'] = annotated.state.map(OUTCOMES)
    annotated['new_evidence_only_outcome'] = annotated.new_state.map(OUTCOMES)
    columns = KEY + ['candidate_0','candidate_1','family','fold','baseline_observed_sdi_count','baseline_evidence_state','strategy',
                     'observed','peak_gained','peak_lost','true_intensity','alt_intensity','true_cuts','alt_cuts',
                     'post_expansion_outcome','new_evidence_only_outcome','new_true_intensity','new_alt_intensity','new_true_cuts','new_alt_cuts']
    names = dict(candidate_0='true_candidate',candidate_1='alternative_candidate',observed='expanded_observed_sdi_count',
                 peak_gained='new_observed_sdi_count',peak_lost='lost_baseline_sdi_count',true_intensity='expanded_true_tic_pct',
                 alt_intensity='expanded_alternative_tic_pct',true_cuts='expanded_true_cleavage_count',alt_cuts='expanded_alternative_cleavage_count')
    results = annotated[columns].rename(columns=names).sort_values(KEY+['strategy'])
    summary_rows, uncalled_rows = [], []
    for dataset, (n, psms, sizes, totals) in EXPECTED.items():
        base = baseline[baseline.dataset.eq(dataset)]
        assert len(base) == n and base.psm_id.nunique() == psms
        np.testing.assert_array_equal(base.baseline_state.value_counts().reindex(STATES),sizes)
        for scope, outcome in SCOPES.items():
            for state in STATES:
                if outcome == 'post_expansion_outcome':
                    baseline_outcomes = base.loc[base.baseline_state.eq(state), 'baseline_state'].map(OUTCOMES)
                    summary_rows.append(dict(dataset=dataset, evidence_scope=scope, baseline_evidence_state=STATES[state],
                                             strategy='Baseline', **outcome_stats(baseline_outcomes)))
                for strategy in STRATEGIES:
                    selection = annotated.query('dataset == @dataset and baseline_state == @state and strategy == @strategy')
                    assert len(selection) == sizes[list(STATES).index(state)]
                    summary_rows.append(dict(dataset=dataset, evidence_scope=scope, baseline_evidence_state=STATES[state],
                                             strategy=strategy, **outcome_stats(selection[outcome])))
            for i, strategy in enumerate(STRATEGIES):
                selection = annotated.query('dataset == @dataset and strategy == @strategy')
                aggregate = outcome_stats(selection[outcome])
                reference = complete_ref if outcome == 'post_expansion_outcome' else new_ref
                row = reference.query('dataset == @dataset and strategy == @strategy').iloc[0]
                actual = tuple(aggregate[key] for key in ['correct','incorrect','uncalled'])
                assert actual == tuple(row[['correct','incorrect','uncalled']])
                if outcome == 'post_expansion_outcome':
                    assert actual == totals[i]
                uncalled = selection[selection.baseline_state.isin([0,1])]
                assert len(uncalled) == sum(sizes[:2])
                uncalled_rows.append(dict(dataset=dataset,evidence_scope=scope,baseline_evidence_state='Combined uncalled',
                                          strategy=strategy,**outcome_stats(uncalled[outcome])))
    summary = pd.DataFrame(summary_rows)
    uncalled = pd.DataFrame(uncalled_rows)
    totals = summary.groupby(['dataset','evidence_scope','strategy'])[['correct','incorrect','uncalled']].sum()
    for (dataset, scope, strategy), row in totals.iterrows():
        reference = complete_ref if scope == 'Complete expanded evidence' else new_ref
        expected = reference.query('dataset == @dataset and strategy == @strategy').iloc[0]
        np.testing.assert_array_equal(row, expected[['correct','incorrect','uncalled']])
    results.to_parquet(OUT/'candidate_pair_results.parquet',index=False)
    summary.to_csv(OUT/'summary.tsv',sep='\t',index=False,na_rep='NA')
    uncalled.to_csv(OUT/'previously_uncalled.tsv',sep='\t',index=False,na_rep='NA')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'font.weight':'normal',
                         'axes.titleweight':'normal','axes.spines.top':False,'axes.spines.right':False,
                         'axes.linewidth':.7,'pdf.fonttype':42})
    for (dataset,scope), table_rows in summary.groupby(['dataset','evidence_scope'],sort=False):
        plot(dataset,scope,table_rows)
    write_report(results,summary,uncalled)


if __name__ == '__main__':
    main()
