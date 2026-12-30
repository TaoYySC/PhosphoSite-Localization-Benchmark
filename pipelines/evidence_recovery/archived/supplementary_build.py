"""Aggregate frozen Figure 3 records and export combined supplementary figures."""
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
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.cbook import boxplot_stats
import numpy as np
import pandas as pd
from PIL import Image

CODE = Path(__file__).resolve().parents[3]
ROOT = DATA
OUT = ROOT / 'Figure3_Supplementary_Final'
RECON = ROOT / 'Figure3_Reconstructed'
UPDATED = ROOT / 'Figure3_Updated'
DATASETS = ['PXD000138', 'PXD031171']
STRATEGIES = ['Baseline', 'T', 'P', 'TP']
EXPANSIONS = STRATEGIES[1:]
ROUTES = dict(zip(STRATEGIES, ['#525A68', '#3572A6', '#8962A9', '#76628B']))
BLUE, ORANGE, LIGHT = '#145A87', '#BB5719', '#D8DCE0'
INK = '#25282C'
KEY = ['dataset', 'psm_id', 'isomer_pair_id']
STRAT_KEY = KEY + ['strategy']
EXPECTED = dict(zip(DATASETS, [(14010, 4684, 7957, 8003, 248), (14723, 3146, 6538, 6627, 449)]))
STEMS = {
    'A': 'S3A_recovered_peak_quality',
    'B': 'S3B_new_evidence_discrimination',
    'C': 'S3C_joint_expansion_specificity_loss',
    'D': 'S3D_accuracy_coverage_tradeoff',
    'E': 'S3E_remaining_limitations',
}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'font.weight': 'normal',
    'axes.titleweight': 'normal', 'axes.titlesize': 9, 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': .7,
    'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK,
    'ytick.color': INK, 'savefig.facecolor': 'white', 'legend.frameon': False,
    'grid.color': '#E3E6E9', 'grid.linewidth': .55, 'axes.axisbelow': True,
})


def read(path):
    return pd.read_csv(path, sep='\t')


def archive_read(archive, name):
    with archive.extractfile(name) as source:
        if name.endswith('.parquet'):
            return pd.read_parquet(BytesIO(source.read()))
        return pd.read_csv(source, sep='\t')


def tsv(name, data):
    data.to_csv(OUT / 'tables' / f'{name}.tsv', sep='\t', index=False, na_rep='NA')


def export(fig, letter, title):
    stem = OUT / STEMS[letter]
    fig.savefig(stem.with_suffix('.pdf'), metadata={'Title': f'S3{letter} {title}'})
    fig.savefig(stem.with_suffix('.png'), dpi=600)
    plt.close(fig)
    with Image.open(stem.with_suffix('.png')) as image:
        assert all(abs(dpi - 600) < .02 for dpi in image.info['dpi'])


def label_row(fig, ax, dataset, n=None):
    bounds = ax.get_position()
    label = dataset if n is None else f'{dataset}\nn = {n:,} pairs'
    fig.text(.033 if n is not None else .025, (bounds.y0 + bounds.y1) / 2, label,
             rotation=90, ha='center', va='center')


def audit_cohorts(metrics, archive):
    frozen = pd.read_parquet(UPDATED / 'source_data/paired_states.parquet')
    frozen = frozen[frozen.strategy.isin(STRATEGIES)].set_index(STRAT_KEY).sort_index()
    current = metrics.set_index(STRAT_KEY, verify_integrity=True).sort_index()
    assert current.index.equals(frozen.index)
    for column, reference in [('state', 'state'), ('strict', 'strict_called'),
                              ('peak_gained', 'new_sd_peak_assignments')]:
        np.testing.assert_array_equal(current[column], frozen[reference])
    states = metrics.pivot(index=KEY, columns='strategy', values='state')
    transitions = read(UPDATED / 'tables/transitions.tsv')
    waterfall = read(ROOT / 'Figure3_By_Baseline_Evidence/integration_evidence_loss_3D1.tsv').set_index('dataset', verify_integrity=True)
    loss_trace = archive_read(archive, 'integration_loss_trace.tsv')
    audit = []
    for dataset in DATASETS:
        total, psms, uncalled, nontrue, loss_n = EXPECTED[dataset]
        dataset_states = states.xs(dataset, drop_level=False)
        baseline = dataset_states.Baseline
        assert (len(baseline), baseline.index.get_level_values('psm_id').nunique()) == (total, psms)
        assert (baseline.lt(2).sum(), baseline.ne(2).sum()) == (uncalled, nontrue)
        for strategy in STRATEGIES:
            counts = pd.crosstab(baseline, dataset_states[strategy]).reindex(
                index=range(4), columns=range(4), fill_value=0)
            reference = transitions.query('dataset == @dataset and strategy == @strategy')
            reference = reference.pivot(index='baseline_state', columns='expanded_state', values='n')
            np.testing.assert_array_equal(counts, reference)
        single = baseline.ne(2) & (dataset_states['T'].eq(2) | dataset_states.P.eq(2))
        joint = baseline.ne(2) & dataset_states.TP.eq(2)
        lost = single & ~joint
        row = waterfall.loc[dataset]
        assert (single.sum(), lost.sum(), (joint & ~single).sum(), joint.sum()) == (
            row.t_union_p, loss_n, row.tp_only, row.final_tp)
        assert single.sum() - lost.sum() + (joint & ~single).sum() == joint.sum()
        traced = loss_trace.query('dataset == @dataset').set_index(KEY).index.unique()
        assert set(traced) == set(lost[lost].index)
        audit.append(dict(dataset=dataset, total_pairs=total, unique_psms=psms,
                          baseline_uncalled_pairs=uncalled, baseline_nontrue_pairs=nontrue,
                          single_source_true_supported_pairs=int(single.sum()),
                          integration_loss_pairs=loss_n, integration_loss_unique_psms=
                          lost[lost].index.get_level_values('psm_id').nunique(),
                          tp_only_true_supported_pairs=int((joint & ~single).sum()),
                          tp_recovered_true_supported_pairs=int(joint.sum())))
    tsv('cohort_and_transition_audit', pd.DataFrame(audit))
    return states, loss_trace


def peak_quality(metrics, trace):
    assert not trace.duplicated(STRAT_KEY + ['peak_id']).any()
    accepted = trace.loc[trace.ion.notna()].copy()
    accepted['assignment_scope'] = np.select(
        [accepted.strategy.eq('Baseline'), accepted.baseline_ion.isna()],
        ['Baseline diagnostic', 'New diagnostic'], default='Retained baseline diagnostic')
    expected = metrics.set_index(STRAT_KEY)
    for subset, metric in [(accepted, 'observed'),
                           (accepted[accepted.assignment_scope.eq('New diagnostic')], 'peak_gained')]:
        counts = subset.groupby(STRAT_KEY).size().reindex(expected.index, fill_value=0)
        np.testing.assert_array_equal(counts, expected[metric])
    baseline = accepted[accepted.strategy.eq('Baseline')].set_index(KEY + ['peak_id'])
    retained = accepted[accepted.assignment_scope.eq('Retained baseline diagnostic')]
    retained = retained.join(baseline[['TIC_percent', 'experimental_mz']], on=KEY + ['peak_id'], rsuffix='_baseline')
    for column in ['TIC_percent', 'experimental_mz']:
        np.testing.assert_allclose(retained[column], retained[column + '_baseline'], rtol=0, atol=0)
    cohort_tic = pd.read_parquet(UPDATED / 'source_data/cohort_audit.parquet',
                                columns=['dataset', 'psm_id', 'eligible_peak_total_intensity'])
    cohort_tic = cohort_tic.rename(columns={'eligible_peak_total_intensity': 'original_tic'})
    accepted = accepted.merge(cohort_tic, on=['dataset', 'psm_id'], validate='m:1')
    assert len(accepted) == int(metrics.observed.sum()) and accepted.original_tic.gt(0).all()
    accepted['abs_ppm'] = accepted.ppm.abs()
    assert np.isfinite(accepted[['TIC_percent', 'abs_ppm']]).all().all()
    assert accepted.TIC_percent.gt(0).all()
    source_columns = STRAT_KEY + ['assignment_scope', 'peak_id', 'side', 'cleavage', 'ion',
                                  'experimental_mz', 'original_tic', 'TIC_percent', 'ppm', 'abs_ppm']
    accepted[source_columns].to_parquet(OUT / 'tables/S3A_peak_assignments.parquet', index=False)
    stats = []
    for (dataset, strategy, scope), group in accepted.groupby(['dataset', 'strategy', 'assignment_scope']):
        for metric in ['TIC_percent', 'abs_ppm']:
            values = group[metric]
            box = boxplot_stats(values)[0]
            stats.append(dict(dataset=dataset, strategy=strategy, assignment_scope=scope, metric=metric,
                              pair_peak_instances=len(group), unique_psm_peak_instances=
                              group[['psm_id', 'peak_id']].drop_duplicates().shape[0],
                              contributing_pairs=group[KEY].drop_duplicates().shape[0],
                              contributing_unique_psms=group.psm_id.nunique(), minimum=values.min(),
                              q1=box['q1'], median=box['med'], q3=box['q3'], maximum=values.max(),
                              whisker_low=box['whislo'], whisker_high=box['whishi'], outliers=len(box['fliers'])))
    tsv('S3A_peak_quality_summary', pd.DataFrame(stats))

    # The verified Figure 3 controls preserve pair events and assignment counts only.
    shifts = pd.read_parquet(UPDATED / 'source_data/shift_controls.parquet')
    shifts = shifts[shifts.strategy.isin(EXPANSIONS)].copy()
    offsets = [-10., -5., 5., 10.]
    assert sorted(shifts.shift_da.unique()) == offsets
    assert not shifts.duplicated(STRAT_KEY + ['shift_da']).any()
    pairs = metrics[metrics.strategy.isin(EXPANSIONS)][STRAT_KEY + ['peak_gained']]
    target = pairs.rename(columns={'peak_gained': 'new_sd_peak_assignments'}).assign(shift_da=0.)
    controls = pd.concat([target, shifts[target.columns]], ignore_index=True)
    controls['has_new_assignment'] = controls.new_sd_peak_assignments.gt(0)
    by_shift = controls.groupby(['dataset', 'strategy', 'shift_da']).agg(
        matched_pairs=('has_new_assignment', 'sum'), tested_pairs=('has_new_assignment', 'size'),
        new_pair_peak_assignments=('new_sd_peak_assignments', 'sum'),
        tested_unique_psms=('psm_id', 'nunique')).reset_index()
    by_shift['pair_match_rate'] = by_shift.matched_pairs / by_shift.tested_pairs
    archived_shift = read(UPDATED / 'tables/matching_controls_by_shift.tsv')
    archived_shift = archived_shift[archived_shift.strategy.isin(EXPANSIONS)].merge(
        by_shift, on=['dataset', 'strategy', 'shift_da'], validate='1:1')
    assert len(archived_shift) == len(DATASETS) * len(EXPANSIONS) * len(offsets)
    np.testing.assert_array_equal(archived_shift.matched, archived_shift.matched_pairs)
    np.testing.assert_array_equal(archived_shift.pairs, archived_shift.tested_pairs)
    tsv('S3A_pair_level_controls_by_offset', by_shift)
    pooled = by_shift.assign(type=np.where(by_shift.shift_da.eq(0), 'Target', 'Shifted')).groupby(
        ['dataset', 'strategy', 'type'])[['matched_pairs', 'tested_pairs']].sum().reset_index()
    pooled['pair_match_rate'] = pooled.matched_pairs / pooled.tested_pairs
    control_ref = read(UPDATED / 'tables/matching_controls.tsv').query('strategy in @EXPANSIONS')
    compared = pooled.merge(control_ref, on=['dataset', 'strategy', 'type'], validate='1:1')
    assert len(compared) == len(pooled) == len(control_ref)
    np.testing.assert_array_equal(compared.matched_pairs, compared.n)
    np.testing.assert_array_equal(compared.tested_pairs, compared.denominator)
    tsv('S3A_pair_level_controls_pooled', pooled)
    tsv('S3A_coordinate_level_controls_availability', by_shift[['dataset', 'strategy', 'shift_da']].assign(
        window_da=.02, eligible_coordinates=np.nan, matched_coordinates=np.nan, match_rate=np.nan,
        status='Unavailable in verified Figure 3 controls'))

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 4.85))
    fig.subplots_adjust(left=.102, right=.979, bottom=.174, top=.957, hspace=.60, wspace=.42)
    labels = ['Baseline', 'T (new)', 'P (new)', 'TP (new)']
    for i, dataset in enumerate(DATASETS):
        ecdf, box, bars = axes[i]
        shown = accepted.query('dataset == @dataset and assignment_scope != "Retained baseline diagnostic"')
        for strategy, style in zip(STRATEGIES, ['-', '--', '-.', ':']):
            values, counts = np.unique(shown.loc[shown.strategy.eq(strategy), 'TIC_percent'], return_counts=True)
            mass = np.cumsum(counts) / counts.sum()
            ecdf.step(np.r_[.003, values, 100], np.r_[0, mass, 1], where='post',
                      lw=1.25, color=ROUTES[strategy], ls=style)
        ecdf.set(xscale='log', xlim=(.003, 100), ylim=(0, 1.02), xlabel='Peak intensity (% original TIC)',
                 ylabel='Cumulative fraction', yticks=[0, .25, .5, .75, 1])
        ecdf.grid(axis='y')
        label_row(fig, ecdf, dataset)
        ppm = [shown.loc[shown.strategy.eq(s), 'abs_ppm'] for s in STRATEGIES]
        bp = box.boxplot(ppm, widths=.56, patch_artist=True, showfliers=True,
                         flierprops={'marker': '.', 'markersize': 1.1, 'markeredgewidth': 0,
                                     'markerfacecolor': '#A8ADB3', 'alpha': .40},
                         medianprops={'color': INK, 'linewidth': 1})
        for patch, strategy in zip(bp['boxes'], STRATEGIES):
            patch.set(facecolor=ROUTES[strategy], alpha=.52, edgecolor=INK, linewidth=.7)
        box.set(xticks=range(1, 5), xticklabels=['Base', 'T', 'P', 'TP'], ylim=(0, 185),
                ylabel='Absolute mass error (ppm)', yticks=[0, 50, 100, 150])
        box.grid(axis='y')
        group = pooled.query('dataset == @dataset').pivot(index='strategy', columns='type', values='pair_match_rate')
        x = np.arange(3)
        bars.bar(x - .19, 100 * group.loc[EXPANSIONS, 'Target'], width=.34, color=BLUE, label='Target')
        bars.bar(x + .19, 100 * group.loc[EXPANSIONS, 'Shifted'], width=.34, color='#C3C8CE',
                 edgecolor='#747D87', hatch='///', linewidth=.5, label='Shifted ±5/10 Da')
        bars.set(xticks=x, xticklabels=EXPANSIONS, ylim=(0, 100), ylabel='Pairs with ≥1 new match (%)',
                 yticks=[0, 25, 50, 75, 100])
        bars.grid(axis='y')
        if i == 0:
            bars.legend(loc='upper center', bbox_to_anchor=(.5, 1.02), ncol=2, fontsize=6.3,
                        handlelength=1.4, columnspacing=.8, borderaxespad=.15)
    styles = ['-', '--', '-.', ':']
    handles = [Line2D([], [], color=ROUTES[s], ls=ls, lw=1.3, label=label)
               for s, ls, label in zip(STRATEGIES, styles, labels)]
    fig.legend(handles=handles, ncol=4, loc='lower left', bbox_to_anchor=(.093, .024), fontsize=7)
    export(fig, 'A', 'Quality and specificity of recovered diagnostic information')


def new_evidence(archive, metrics, states):
    eligible = states[states.Baseline.lt(2)][['Baseline']].rename(columns={'Baseline': 'baseline_state'})
    rows = metrics.query('strategy in @EXPANSIONS').merge(eligible.reset_index(), on=KEY, validate='m:1')
    rows['outcome'] = rows.new_state.map({0: 'Uncalled', 1: 'Uncalled', 2: 'Correct', 3: 'Incorrect'})
    rows[STRAT_KEY + ['family', 'fold', 'baseline_state', 'outcome', 'peak_gained', 'new_true_intensity',
                      'new_alt_intensity', 'new_true_cuts', 'new_alt_cuts']].to_parquet(
        OUT / 'tables/S3B_baseline_uncalled_pair_outcomes.parquet', index=False)
    categories = ['Correct', 'Incorrect', 'Uncalled']
    grouped = rows.groupby(['dataset', 'strategy'])
    summary = grouped.outcome.value_counts().unstack(fill_value=0)[categories].reset_index()
    summary[['n', 'unique_psms']] = grouped.agg(n=('outcome', 'size'), unique_psms=('psm_id', 'nunique')).to_numpy()
    np.testing.assert_array_equal(summary[categories].sum(axis=1), summary.n)
    reference = read(ROOT / 'Figure3_E1_With_Baseline/previously_uncalled.tsv')
    reference = reference.query('evidence_scope == "Newly recovered evidence alone"')
    archive_full = archive_read(archive, 'new_evidence_evaluation.tsv')
    archive_full = archive_full.query('cohort == "New evidence alone"').set_index(['dataset', 'strategy'])
    all_calls = metrics.query('strategy in @EXPANSIONS').assign(
        correct=lambda q: q.new_state.eq(2), incorrect=lambda q: q.new_state.eq(3)).groupby(
        ['dataset', 'strategy'])[['correct', 'incorrect']].sum()
    np.testing.assert_array_equal(all_calls, archive_full.loc[all_calls.index, all_calls.columns])
    check = summary.merge(reference, on=['dataset', 'strategy'], validate='1:1')
    for category in categories:
        np.testing.assert_array_equal(check[category], check[category.lower()])
        summary[category.lower() + '_pct'] = 100 * summary[category] / summary.n
    np.testing.assert_array_equal(check.n, check.total_candidate_pairs)
    summary['accuracy_pct'] = 100 * summary.Correct / (summary.Correct + summary.Incorrect)
    summary['coverage_pct'] = 100 * (summary.Correct + summary.Incorrect) / summary.n
    tsv('S3B_new_evidence_outcomes', summary.rename(columns={c: c.lower() for c in categories}))

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.7, 3.95))
    fig.subplots_adjust(left=.105, right=.69, top=.865, bottom=.15, hspace=.38)
    colors = [BLUE, ORANGE, LIGHT]
    for i, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        group = summary.query('dataset == @dataset').set_index('strategy').loc[EXPANSIONS]
        n = EXPECTED[dataset][2]
        assert group.n.eq(n).all()
        label_row(fig, ax, dataset, n)
        left = np.zeros(3)
        for category, color in zip(categories, colors):
            pct = group[category.lower() + '_pct'].to_numpy()
            ax.barh(EXPANSIONS, pct, left=left, color=color, height=.61, edgecolor='white', linewidth=.5)
            left += pct
        assert np.allclose(left, 100)
        for x, category, color in zip([1.12, 1.27, 1.42], categories, [BLUE, ORANGE, INK]):
            if i == 0:
                ax.text(x, 1.10, category, transform=ax.transAxes, ha='center', va='bottom', color=color)
            for y, value in enumerate(group[category.lower() + '_pct']):
                ax.text(x, y, f'{value:.2f}%', transform=ax.get_yaxis_transform(), ha='center', va='center', color=color)
        ax.set(xlim=(0, 100), ylim=(2.65, -.65), xticks=np.arange(0, 101, 20))
        ax.grid(axis='x')
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[-1].set_xlabel('Baseline-uncalled candidate pairs (%)')
    export(fig, 'B', 'Independent discrimination by newly recovered evidence')


def integration(archive, metrics, trace, loss_trace):
    mechanisms = {
        'shared_verified': 'Diagnostic peak becomes shared',
        'true_cleavages_reduced': 'Fewer independent true-side cleavages',
        'ratio_reduced': 'Lower true-to-alternative intensity ratio',
        'alternative_intensity_increased': 'Higher alternative-side diagnostic intensity',
    }
    frequencies = archive_read(archive, 'integration_loss_frequencies.tsv')
    by_pair = loss_trace.groupby(KEY)[list(mechanisms)].any()
    plotted = frequencies[frequencies.mechanism.isin(mechanisms)].copy()
    plotted['characteristic'] = plotted.mechanism.map(mechanisms)
    for row in plotted.itertuples():
        assert row.n == len(by_pair.loc[row.dataset]) == EXPECTED[row.dataset][4]
        assert row.count == by_pair.loc[row.dataset, row.mechanism].sum()
        assert np.isclose(row.fraction, row.count / row.n)
    tsv('S3C_integration_loss_characteristics', plotted)
    tsv('S3C_integration_loss_pair_flags', by_pair.reset_index())
    tsv('S3C_integration_loss_single_strategy_traces', loss_trace)
    competition = archive_read(archive, 'integration_peak_competition.parquet')
    spectra = archive_read(archive, 'loss_spectra.parquet')
    psm = pd.read_parquet(UPDATED / 'source_data/cohort_audit.parquet').set_index('psm_id')
    fig = plt.figure(figsize=(9.2, 5.65))
    grid = fig.add_gridspec(2, 2, left=.092, right=.973, bottom=.125, top=.926,
                           height_ratios=[1, 1.15], hspace=.64, wspace=.30)
    ax = fig.add_subplot(grid[0, :])
    ax.set_position([.355, .574, .529, .30])
    palette = [BLUE, '#8962A9']
    for j, (dataset, color) in enumerate(zip(DATASETS, palette)):
        group = plotted.query('dataset == @dataset').set_index('mechanism').loc[list(mechanisms)]
        y = np.arange(4) + [-.17, .17][j]
        ax.barh(y, 100 * group.fraction, height=.30, color=color,
                label=f'{dataset} (n = {EXPECTED[dataset][4]})', zorder=2)
        ax.errorbar(100 * group.fraction, y, xerr=[100 * (group.fraction - group.low),
                    100 * (group.high - group.fraction)], fmt='none', ecolor=INK,
                    elinewidth=.75, capsize=2, zorder=3)
        for yy, row in zip(y, group.itertuples()):
            ax.text(row.high * 100 + 1.4, yy, f'{row.count}/{row.n}', va='center', fontsize=7.1, color=color)
    ax.set(xlim=(0, 111), xticks=np.arange(0, 101, 20), ylim=(3.52, -.5),
           yticks=range(4), yticklabels=list(mechanisms.values()), xlabel='Integration-loss pairs (%)')
    ax.grid(axis='x')
    ax.tick_params(axis='y', length=0, pad=7)
    ax.spines['left'].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(.45, 1.005), ncol=2, borderaxespad=0, fontsize=7.3)
    examples, examples_peaks = [], []
    for j, dataset in enumerate(DATASETS):
        sax = fig.add_subplot(grid[1, j])
        picks = archive_read(archive, f'spectrum_examples_{dataset}.tsv')
        case, = picks.query('figure_id == "Fig3C4a"').itertuples(index=False)
        pid, pair, strategy, peak = case.psm_id, case.isomer_pair_id, case.strategy, int(case.peak_id)
        key = (dataset, pid, pair)
        assert by_pair.loc[key, 'shared_verified']
        verified = loss_trace.query('psm_id == @pid and isomer_pair_id == @pair and single_strategy == @strategy')
        assert len(verified) == 1 and verified.shared_verified.all()
        selected = trace.query('psm_id == @pid and isomer_pair_id == @pair and peak_id == @peak')
        before, = selected.query('strategy == @strategy').itertuples(index=False)
        assert pd.notna(before.ion)
        integrated = selected.query('strategy == "TP"')
        assert integrated.ion.isna().all()
        side = int(before.side)
        rival = competition.query('psm_id == @pid and isomer_pair_id == @pair and peak_id == @peak '
                                   'and single_strategy == @strategy and side != @side and added_coordinate')
        comp = rival.loc[rival.ppm.abs().idxmin()]
        raw, = spectra.query('psm_id == @pid and isomer_pair_id == @pair').itertuples(index=False)
        mz, tic = raw.mz, raw.TIC_percent
        assert mz[peak] == before.experimental_mz and np.isclose(tic[peak], before.TIC_percent)
        assert abs(mz[peak] - comp.theoretical_mz) <= .02 and np.isclose(tic.sum(), 100)
        record, = metrics.query('psm_id == @pid and isomer_pair_id == @pair and strategy == @strategy').itertuples(index=False)
        seq = psm.loc[pid, 'peptide_sequence']
        candidates = [f'{seq[p-1]}{p}' for p in [record.candidate_0, record.candidate_1]]
        examples.append(dict(dataset=dataset, psm_id=pid, isomer_pair_id=pair, strategy=strategy,
                             integrated_strategy='TP', peptide_sequence=seq, peak_id=peak, observed_mz=mz[peak],
                             original_tic=psm.loc[pid, 'eligible_peak_total_intensity'], TIC_percent=tic[peak],
                             single_candidate=candidates[side], single_ion=before.ion,
                             single_cleavage=int(before.cleavage), single_ppm=before.ppm,
                             competing_candidate=candidates[1-side], competing_ion=comp.ion,
                             competing_cleavage=int(comp.cleavage), competing_mz=comp.theoretical_mz,
                             competing_ppm=comp.ppm, tp_assignment='Shared'))
        examples_peaks.extend(dict(dataset=dataset, psm_id=pid, isomer_pair_id=pair, peak_id=k,
                                   observed_mz=m, TIC_percent=intensity, highlighted=k == peak)
                              for k, (m, intensity) in enumerate(zip(mz, tic)))
        sax.vlines(mz, 0, tic, color='#ABB3BC', lw=.46)
        sax.vlines(mz[peak], 0, tic[peak], color=ORANGE, lw=1.65, zorder=4)
        sax.scatter(mz[peak], tic[peak], s=14, color=ORANGE, zorder=5)
        sax.set_ylim(0, max(tic) * 1.8)
        sax.set(xlabel='Experimental m/z', ylabel='Peak intensity (% original TIC)')
        sax.text(.03, .96, f'{dataset}  ·  {candidates[0]} vs {candidates[1]}\n'
                 f'{strategy} only  ·  {candidates[side]} {before.ion} ({before.ppm:+.2f} ppm)\n'
                 f'TP adds  ·  {candidates[1-side]} {comp.ion} ({comp.ppm:+.2f} ppm)',
                 ha='left', va='top', transform=sax.transAxes, fontsize=7, linespacing=1.45)
        sax.annotate(f'{mz[peak]:.5f} m/z · shared under TP', xy=(mz[peak], tic[peak]),
                     xycoords='data', xytext=(.57, .59), textcoords='axes fraction',
                     ha='center', va='bottom', fontsize=6.9, color=ORANGE, zorder=5,
                     bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.0},
                     arrowprops={'arrowstyle': '-', 'color': ORANGE, 'lw': .8})
    tsv('S3C_spectrum_example_annotations', pd.DataFrame(examples))
    tsv('S3C_spectrum_example_peaks', pd.DataFrame(examples_peaks))
    export(fig, 'C', 'Diagnostic specificity loss during joint expansion')


def tradeoff(archive, metrics):
    grid = archive_read(archive, 'accuracy_coverage_grid.tsv')
    fixed = archive_read(archive, 'fixed_accuracy.tsv')
    folds = archive_read(archive, 'fold_calibration.tsv')
    grid_folds = archive_read(archive, 'accuracy_by_heldout_fold.tsv')
    threshold_key = ['dataset', 'strategy', 'ratio', 'margin', 'min_cleavages']
    counts = ['n', 'correct', 'incorrect', 'uncalled']
    np.testing.assert_array_equal(grid_folds.groupby(threshold_key)[counts].sum().sort_index(),
                                  grid.set_index(threshold_key)[counts].sort_index())
    for table in [grid, fixed[fixed.accuracy.notna()]]:
        called = table.correct + table.incorrect
        np.testing.assert_array_equal(called + table.uncalled, table.n)
        np.testing.assert_allclose(table.accuracy, table.correct / called)
        np.testing.assert_allclose(table.coverage, called / table.n)
    assert len(fixed) == 32 and len(folds) == 160
    for _, row in fixed.iterrows():
        selected = folds[(folds.dataset.eq(row.dataset)) & (folds.strategy.eq(row.strategy)) &
                         (folds.target.eq(row.target))]
        assert selected.fold.nunique() == 5 and row.n == EXPECTED[row.dataset][0]
        qualifies = selected.status.eq('Selected')
        if not qualifies.all():
            assert pd.isna(row.accuracy) and pd.isna(row.achievable_coverage)
            continue
        evaluated = selected.merge(grid_folds, on=threshold_key + ['fold'], validate='1:1')
        assert len(evaluated) == 5 and evaluated.n.sum() == row.n
        np.testing.assert_array_equal(evaluated.heldout_calls, evaluated.correct + evaluated.incorrect)
        np.testing.assert_array_equal(evaluated.heldout_correct, evaluated.correct)
        assert (row.correct, row.incorrect, row.uncalled) == tuple(evaluated[counts[1:]].sum())
        assert (selected.training_correct >= selected.target * selected.training_calls).all()
        if row.status == 'Achieved':
            assert row.accuracy >= row.target and row.achievable_coverage == row.coverage
        else:
            assert pd.isna(row.achievable_coverage)
    for operation, qualifier in [('Original', metrics.state.ge(2)), ('Stricter', metrics.strict)]:
        check = metrics.assign(correct=qualifier & metrics.state.eq(2),
                               incorrect=qualifier & metrics.state.eq(3), uncalled=~qualifier)
        check = check.groupby(['dataset', 'strategy'])[counts[1:]].sum().sort_index()
        expected = grid[grid.operating_point.eq(operation)].set_index(['dataset', 'strategy'])[counts[1:]]
        np.testing.assert_array_equal(check, expected.sort_index())
    curve = grid.loc[(grid.margin.eq(0) & grid.min_cleavages.eq(2)) | grid.operating_point.eq('Stricter')]
    for name, frame in [('threshold_grid', grid), ('plotted_threshold_points', curve),
                        ('threshold_grid_by_fold', grid_folds), ('fixed_accuracy', fixed), ('fold_threshold_selection', folds)]:
        tsv(f'S3D_{name}', frame)
    plot_tradeoff(fixed)


def plot_tradeoff(fixed):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.55))
    fig.subplots_adjust(left=.085, right=.985, bottom=.257, top=.772, wspace=.105)
    targets = [.95, .98, .99, .995]
    coverage_colors = LinearSegmentedColormap.from_list('coverage', ['#F6FAFD', '#85AECF'])
    norm = Normalize(0, 100)
    for ax, dataset in zip(axes, DATASETS):
        n = EXPECTED[dataset][0]
        results = fixed.loc[fixed.dataset.eq(dataset)].set_index(['strategy', 'target'], verify_integrity=True)
        assert len(results) == len(STRATEGIES) * len(targets)
        ax.text(.5, 1.205, f'{dataset}  ·  n = {n:,} pairs', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=9)
        for y, strategy in enumerate(STRATEGIES):
            for x, target in enumerate(targets):
                row = results.loc[strategy, target]
                hatch = None
                if row.status == 'Achieved':
                    value = 100 * row.achievable_coverage
                    bg = coverage_colors(norm(value))
                    label = f'{value:.2f}%'
                    detail = f'{100 * row.coverage_low:.1f}–{100 * row.coverage_high:.1f}'
                elif row.status == 'Held-out accuracy below target':
                    bg = '#FCF1E8'
                    label = 'Below target'
                    detail = f'{100 * row.accuracy:.2f}% acc.'
                elif row.status.startswith('No qualifying training threshold'):
                    bg = '#F8F9FA'
                    hatch = '///'
                    label = 'No threshold'
                    detail = ''
                else:
                    assert row.status == 'No held-out calls', row.status
                    bg = '#F8F9FA'
                    label = 'No calls'
                    detail = ''
                ax.add_patch(Rectangle((x - .48, y - .46), .96, .92, facecolor=bg,
                                       edgecolor='#DCE1E6', linewidth=.55, hatch=hatch))
                if detail:
                    ax.text(x, y - .14, label, ha='center', va='center', fontsize=8.1)
                    ax.text(x, y + .20, detail, ha='center', va='center', fontsize=6.9)
                else:
                    ax.text(x, y, label, ha='center', va='center', fontsize=8.1,
                            bbox={'facecolor': bg, 'edgecolor': 'none', 'pad': 1.2})
        ax.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), xticks=range(4),
               xticklabels=['95%', '98%', '99%', '99.5%'], yticks=range(4), yticklabels=STRATEGIES)
        ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=5)
        ax.tick_params(axis='y', length=0, pad=5, labelleft=ax is axes[0])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel('Target accuracy', labelpad=6)
    color_ax = fig.add_axes([.32, .101, .36, .038])
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=coverage_colors),
                            cax=color_ax, orientation='horizontal', ticks=[0, 25, 50, 75, 100])
    colorbar.set_label('Held-out coverage (%)', labelpad=2)
    colorbar.ax.tick_params(length=2, pad=2, labelsize=7)
    colorbar.outline.set_linewidth(.5)
    colorbar.solids.set_rasterized(False)
    export(fig, 'D', 'Held-out coverage at fixed accuracy targets')


def limitations(archive, states):
    labels = {
        'Recovered True-supported': 'Recovered Reference-supported',
        'Theoretical': 'Theoretical limitation',
        'Experimental observation': 'No experimental observation',
        'Quality or cleavage': 'Insufficient peak quality or independent cleavage support',
        'Ambiguous': 'Ambiguous evidence',
        'Conflicting': 'Conflicting evidence',
        'Indeterminate': 'Indeterminate',
    }
    data = archive_read(archive, 'remaining_limitations.tsv')
    records = []
    for dataset in DATASETS:
        for strategy in EXPANSIONS:
            records.append(archive_read(archive, f'limitations_{dataset}_{strategy}.parquet'))
    detail = pd.concat(records, ignore_index=True).join(states[['Baseline'] + EXPANSIONS], on=KEY, validate='m:1')
    np.testing.assert_array_equal(detail.original_nontrue, detail.Baseline.ne(2))
    eligible = detail[detail.original_nontrue].copy()
    eligible['expanded_state'] = np.select([eligible.strategy.eq(s) for s in EXPANSIONS],
                                           [eligible[s] for s in EXPANSIONS], default=-1)
    np.testing.assert_array_equal(eligible.expanded_state.eq(2), eligible.limitation.eq('Recovered True-supported'))
    np.testing.assert_array_equal(eligible.expanded_state.eq(3), eligible.limitation.eq('Conflicting'))
    detail_counts = eligible.groupby(['dataset', 'strategy', 'limitation']).size()
    data = data.set_index(['dataset', 'strategy', 'limitation'])
    np.testing.assert_array_equal(data['count'], detail_counts.reindex(data.index, fill_value=0))
    data = data.reset_index()
    np.testing.assert_allclose(data.fraction, data['count'] / data.n)
    data['category'] = data.limitation.map(labels)
    data['percentage'] = 100 * data.fraction
    eligible['category'] = eligible.limitation.map(labels)
    eligible[STRAT_KEY + ['category', 'theoretical', 'observed', 'Baseline', 'expanded_state']].to_parquet(
        OUT / 'tables/S3E_baseline_nontrue_pair_limitations.parquet', index=False)
    tsv('S3E_remaining_limitations', data)
    plot_limitations(data)


def plot_limitations(data):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.85, 3.05))
    fig.subplots_adjust(left=.085, right=.985, bottom=.28, top=.835, wspace=.17)
    categories = [
        ('Experimental observation', 'No observed diagnostic peak', '#B4BCC5'),
        ('Quality or cleavage', 'Insufficient peak quality or cleavage support', BLUE),
    ]
    y = np.arange(len(EXPANSIONS))
    for ax, dataset in zip(axes, DATASETS):
        n = EXPECTED[dataset][3]
        part = data.loc[data.dataset.eq(dataset)]
        assert part.n.eq(n).all() and part.groupby('strategy')['count'].sum().eq(n).all()
        ax.text(.5, 1.075, f'{dataset}  ·  n = {n:,} pairs', transform=ax.transAxes,
                ha='center', va='bottom')
        for (category, _, color), offset in zip(categories, [-.18, .18]):
            rows = part.loc[part.limitation.eq(category)].set_index('strategy').loc[EXPANSIONS]
            pct = rows.percentage.to_numpy()
            ax.barh(y + offset, pct, height=.28, color=color)
            for yy, value in zip(y + offset, pct):
                ax.text(value + 1.1, yy, f'{value:.1f}%', va='center', fontsize=7.6)
        ax.set(xlim=(0, 70), ylim=(2.54, -.54), yticks=y, yticklabels=EXPANSIONS,
               xticks=range(0, 71, 10))
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
    fig.supxlabel('Baseline non-Reference-supported candidate pairs (%)', y=.155, fontsize=8)
    handles = [Patch(facecolor=color, label=label) for _, label, color in categories]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .023), ncol=2, fontsize=7.6)
    export(fig, 'E', 'Most common remaining limitations after diagnostic information recovery')


def main():
    with tarfile.open(RECON / 'source_data.tar.gz', 'r:gz') as archive:
        metrics = archive_read(archive, 'pair_metrics.parquet')
        trace = archive_read(archive, 'assignment_trace.parquet')
        states, loss_trace = audit_cohorts(metrics, archive)
        peak_quality(metrics, trace)
        new_evidence(archive, metrics, states)
        integration(archive, metrics, trace, loss_trace)
        tradeoff(archive, metrics)
        limitations(archive, states)


if __name__ == '__main__':
    main()
