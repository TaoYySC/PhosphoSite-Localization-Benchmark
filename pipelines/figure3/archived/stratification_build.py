"""Audit frozen inputs and build the two Figure 3 extension panels."""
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
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[3]
ROOT = DATA
OUT = ROOT / 'Figure3_Stratification_and_Recovery'
MAIN = ROOT / 'results/manuscript_figures/main'
F2 = MAIN / 'Figure2_SpectralEvidence'
SDI = F2 / 'candidate_aware_sdi_20261204_140544/plot_data'
LEDGER = ROOT / 'results/pairwise_diagnostic_information_v1/figure2_def'
F3 = ROOT / 'Figure3_Reconstructed'
F4 = ROOT / 'Figure4_Supplementary'
PARTITIONS = MAIN / 'Figure4_Targeted_Diagnostic_Information_Utilization/input_manifest/partitions.csv'
THRESHOLDS = MAIN / 'Figure3_Mechanistic_Rescue/quadrant_analysis/configs/threshold_selection.json'
DATASETS = ['PXD000138', 'PXD031171']
AGREEMENT = ['Full', 'Dominant', 'Partial', 'Strong']
GROUPS = ['G1', 'G2', 'G3', 'G4']
ALL_GROUPS = GROUPS + ['Zero theory', 'Undefined', 'Unavailable']
STRATEGIES = ['T', 'P', 'TP']
KEY = ['dataset', 'psm_id']
PAIR_KEY = KEY + ['isomer_pair_id']
TRUE, ALT = 2, 3
BOOT, SEED = 2000, 20261216
COLORS = dict(zip(ALL_GROUPS, ['#CFD4DB', '#6CB5AA', '#E5A667', '#8BABD1', '#FAFAFA', '#EEEEEE', '#FFFFFF']))
ROUTES = dict(zip(STRATEGIES, ['#3572A6', '#8962A9', '#76628B']))


def save(frame, stem):
    frame.to_csv(OUT / f'{stem}.tsv', sep='\t', index=False, na_rep='NA')


def check(records, name, passed, detail='', dataset='Both'):
    assert passed, (name, dataset, detail)
    records.append(dict(record_type='audit', dataset=dataset, check=name, status='PASS', detail=detail))


def audited_inputs(records):
    votes = pd.read_parquet(F2 / 'ten_dataset_v2/plot_data/psm_localization_votes.parquet').query('dataset in @DATASETS')
    psm = pd.read_parquet(SDI / 'psm_sdi_metrics.parquet').query('dataset in @DATASETS').set_index(KEY, verify_integrity=True)
    votes = votes.set_index(KEY, verify_integrity=True).loc[psm.index]
    check(records, 'Figure 2 nine-method cohort and vote counts', len(votes) == len(psm) == 98873 and
          votes.max_candidate_votes.eq(psm.max_candidate_votes).all() and
          votes.disagreement_class.eq(psm.disagreement_class).all(), '66,945 and 31,928 PSMs')
    call_path = MAIN / 'Figure1_Benchmark/ten_dataset_v2/plot_data/psm_evaluation.parquet'
    calls = pd.read_parquet(call_path, columns=KEY + ['method','predicted_sites','spectrum_id','common_evaluable','method_evaluable'],
                            filters=[('dataset','in',DATASETS)])
    eligible = calls.loc[calls.common_evaluable & calls.method_evaluable]
    original_calls = eligible.pivot(index=KEY, columns='method', values='predicted_sites').loc[psm.index]
    maxima = [max(Counter(row).values()) for row in original_calls.to_numpy()]
    check(records, 'Nine original complete localization calls reproduce agreement votes',
          original_calls.shape[1] == 9 and original_calls.notna().all().all() and
          np.array_equal(maxima, votes.max_candidate_votes) and
          eligible.set_index(KEY).spectrum_id.eq(psm.spectrum_id.reindex(eligible.set_index(KEY).index)).all())
    psm['agreement'] = np.select([votes.max_candidate_votes.eq(9), votes.max_candidate_votes.ge(7),
                                  votes.max_candidate_votes.ge(5)], AGREEMENT[:3], default='Strong')
    check(records, 'Agreement threshold reproduction', psm.disagreement_class.str.split().str[0].eq(psm.agreement).all())
    check(records, 'Figure 2 physical spectrum keys', psm.spectrum_id.notna().all() and psm.spectrum_id.is_unique and
          np.array_equal(psm.spectrum_id, psm.index.get_level_values('psm_id').str.rsplit(':', n=1).str[0]))

    pairs = pd.read_parquet(SDI / 'candidate_pair_sdi_metrics.parquet').query('dataset in @DATASETS').copy()
    check(records, 'Single-phosphorylation baseline panel', psm.n_phospho.eq(1).all())
    pairs['alt_position'] = pairs.alternative_sites.astype(int)
    selected = (pairs.sort_values(['theoretical_sdi_count', 'alt_position'])
                .drop_duplicates(KEY).set_index(KEY, verify_integrity=True))
    cutoff = json.loads(THRESHOLDS.read_text())['selected_coverage_threshold']
    assert cutoff == 0.20
    theory, observed, coverage = (selected[field] for field in
                                   ['theoretical_sdi_count', 'observed_sdi_count', 'sdi_coverage'])
    check(records, 'Frozen same-pair coverage', np.allclose(coverage, observed / theory.replace(0, np.nan), equal_nan=True)
          and observed.le(theory).all() and theory.ge(0).all() and
          theory.eq(psm.loc[selected.index, 'minimum_pairwise_sdi_count']).all(),
          'Minimum theoretical count among truth–alternative pairs. Ties use ascending alternative position.')
    selected['group'] = np.select([theory.between(1, 3) & coverage.le(cutoff),
                                   theory.between(1, 3) & coverage.gt(cutoff),
                                   theory.ge(4) & coverage.le(cutoff), theory.ge(4) & coverage.gt(cutoff),
                                   theory.eq(0)], GROUPS + ['Zero theory'], default='Undefined')
    psm = psm.join(selected[['group']])
    psm['group'] = psm.group.fillna('Unavailable')
    check(records, 'Representative pair ground truth', psm.loc[selected.index, 'truth_sites'].astype(int).eq(selected.true_sites.astype(int)).all(),
          'Truth is required to choose the representative pair.')

    part = pd.read_csv(PARTITIONS).set_index(KEY, verify_integrity=True)
    legacy = pd.read_parquet(ROOT / 'Figure3_Updated/source_data/cohort_audit.parquet').set_index(KEY, verify_integrity=True)
    outcomes = pd.read_parquet(F4 / 'held_out_enhanced_calls.parquet', columns=KEY + ['group','method','source'])
    check(records, 'Complete Figure 4 call grid', not outcomes.duplicated(KEY + ['method','source']).any() and
          outcomes.method.nunique() == 9 and set(outcomes.source) == set(STRATEGIES) and
          outcomes.groupby(KEY).size().eq(27).all())
    held = outcomes[KEY + ['group']].drop_duplicates().set_index(KEY, verify_integrity=True)
    check(records, 'Actual Figure 4 cohort matches held-out manifest',
          set(held.index) == set(part.loc[part.partition.eq('held_out')].index) and
          held.group.eq(part.loc[held.index, 'group']).all(), '9,803 held-out PSMs')
    for label, reference in [('Figure 4 complete partition manifest', part), ('Figure 3 cohort manifest', legacy)]:
        expected = selected.loc[reference.index]
        same = all(expected[field].eq(reference[field]).all() for field in
                   ['group','pair_id','theoretical_sdi_count','observed_sdi_count'])
        same &= np.allclose(expected.sdi_coverage, reference.sdi_coverage, equal_nan=True)
        meta = psm.loc[reference.index]
        same &= (meta.truth_sites.astype(int).eq(reference.true_position.astype(int)).all() and
                 meta.candidate_sites.eq(reference.candidate_sites).all() and
                 meta.spectrum_id.eq(reference.spectrum_id).all())
        if label.startswith('Figure 4'):
            same &= meta.agreement.eq(reference.cohort).all()
        else:
            same &= (reference.spectrum_id.eq(reference.spectrum_id_legacy).all() and
                     reference.candidate_sites.eq(reference.candidate_sites_legacy).all() and
                     reference.spectrum_id.eq(reference.index.get_level_values('dataset') + ':' +
                                               reference.raw_file + ':scan=' + reference.scan_number.astype(str)).all())
        check(records, label + ' matches baseline pair, coverage, group, spectrum and candidates', same, f'{len(reference):,} PSMs')

    with tarfile.open(F3 / 'source_data.tar.gz', 'r:gz') as archive:
        metrics = pd.read_parquet(BytesIO(archive.extractfile('pair_metrics.parquet').read()))
    states = metrics.groupby(PAIR_KEY, sort=False)
    check(records, 'Fixed distinct pair grid', not metrics.duplicated(PAIR_KEY + ['strategy']).any() and
          set(metrics.strategy) == {'Baseline', *STRATEGIES} and states.size().eq(4).all() and
          states[['candidate_0','candidate_1','family','fold']].nunique().eq(1).all().all())
    check(records, 'Frozen evidence state codes and family blocks', metrics.state.isin(range(4)).all() and
          metrics.family.notna().all() and metrics.groupby(KEY).family.nunique().eq(1).all() and
          metrics.groupby(['dataset','family']).fold.nunique().eq(1).all(), '0 no observed SDIs, 1 insufficient or ambiguous, 2 true-supported, 3 alternative-supported')
    base = metrics.loc[metrics.strategy.eq('Baseline')].set_index(PAIR_KEY, verify_integrity=True)
    expected_counts = pd.read_table(F3 / 'baseline_cohort_audit.tsv').set_index('dataset')
    for ds in DATASETS:
        expected = expected_counts.loc[ds]
        check(records, 'Reconstructed Figure 3 counts', len(base.loc[ds]) == expected.figure3_pairs and
              base.loc[ds].index.get_level_values('psm_id').nunique() == expected.figure3_unique_psms,
              f'{expected.figure3_unique_psms:,} PSMs and {expected.figure3_pairs:,} pairs', ds)
    keys3 = base.reset_index()[KEY].drop_duplicates().set_index(KEY).index
    check(records, 'Figure 3 manifests and cohort intersection', set(keys3) == set(legacy.index) and set(keys3) <= set(held.index) and
          psm.loc[keys3,'agreement'].isin(['Partial','Strong']).all(), 'All 7,830 Figure 3 PSMs match Figure 4 held-out PSMs.')
    fig2_pair = pd.read_parquet(LEDGER / 'D3_directional_pairs.parquet').set_index(PAIR_KEY, verify_integrity=True)
    figure2_recovery = fig2_pair.loc[fig2_pair.index.droplevel('isomer_pair_id').isin(keys3)].loc[base.index]
    evaluated = pairs.set_index(KEY).loc[psm.loc[keys3].index].reset_index()
    def candidate_set(values):
        return frozenset(map(int, values.split(';')))
    pair_meta = base.reset_index().set_index(KEY)
    actual_alts = pair_meta.groupby(level=KEY).candidate_1.agg(frozenset)
    expected_alts = (evaluated.groupby(KEY).alt_position.agg(frozenset).loc[actual_alts.index])
    meta = psm.loc[actual_alts.index]
    complete_alts = [candidate_set(sites) - {int(truth)} for sites, truth in zip(meta.candidate_sites, meta.truth_sites)]
    check(records, 'Figure 3 complete legal truth–alternative pairs', actual_alts.eq(expected_alts).all() and
          list(actual_alts) == complete_alts and
          base.candidate_0.eq(figure2_recovery.truth.astype(int)).all() and
          base.candidate_1.eq(figure2_recovery.alternative.astype(int)).all())
    directional = pd.read_parquet(LEDGER / 'reliable_direction/heldout_candidate_pairs.parquet').set_index(PAIR_KEY).loc[base.index]
    zero = (figure2_recovery.O_truth + figure2_recovery.O_alternative).eq(0)
    baseline_states = np.select([directional.confident_vote & directional.winner_true,
                                 directional.confident_vote & ~directional.winner_true, zero], [TRUE, ALT, 0], default=1)
    check(records, 'Baseline state matches Figure 2 directional audit', np.array_equal(base.state, baseline_states))
    primary = psm.reset_index()
    keys = {'Figure 2 complete': psm.index, 'Figure 3 recovery': keys3, 'Figure 4 held-out': held.index,
            'Figure 4 G2/G3 main': held.loc[held.group.isin(['G2','G3'])].index,
            'Figure 4 development': part.loc[part.partition.eq('development')].index}
    return primary, keys, metrics, expected_counts


def composition(primary, keys, records):
    index = primary.set_index(KEY)
    disjoint = {
        'Figure 2 ∩ Figure 3': keys['Figure 2 complete'].intersection(keys['Figure 3 recovery']),
        'Figure 2 ∩ Figure 4 held-out': keys['Figure 2 complete'].intersection(keys['Figure 4 held-out']),
        'Figure 3 ∩ Figure 4 held-out': keys['Figure 3 recovery'].intersection(keys['Figure 4 held-out']),
        'Figure 2 ∩ Figure 3 ∩ Figure 4 held-out': keys['Figure 2 complete'].intersection(keys['Figure 3 recovery']).intersection(keys['Figure 4 held-out']),
        'Figure 3 ∩ Figure 4 G2/G3 main': keys['Figure 3 recovery'].intersection(keys['Figure 4 G2/G3 main']),
        'Figure 3 ∩ Figure 4 development': keys['Figure 3 recovery'].intersection(keys['Figure 4 development']),
        'Figure 4 held-out outside Figure 3': keys['Figure 4 held-out'].difference(keys['Figure 3 recovery']),
        'Figure 2 outside Figure 3 and Figure 4 held-out': keys['Figure 2 complete'].difference(keys['Figure 3 recovery'].union(keys['Figure 4 held-out'])),
    }
    cohorts, contingency = [], []
    for name, ids in {**keys, **disjoint}.items():
        frame = index.loc[ids].reset_index()
        for ds in DATASETS:
            cell = frame.loc[frame.dataset.eq(ds)]
            counts = pd.crosstab(cell.agreement, cell.group).reindex(index=AGREEMENT, columns=ALL_GROUPS, fill_value=0)
            cohorts.append(dict(dataset=ds, cohort=name, n_psms=len(cell), n_spectra=cell.spectrum_id.nunique(),
                                **counts.sum(axis=1).to_dict(), **counts.sum(axis=0).to_dict()))
            if name not in keys:
                continue
            for agreement in AGREEMENT:
                for group in ALL_GROUPS:
                    contingency.append(dict(dataset=ds, cohort=name, agreement=agreement, group=group,
                                            n_psms=counts.loc[agreement,group], n_agreement=counts.loc[agreement].sum(),
                                            n_agreement_defined=counts.loc[agreement,GROUPS].sum(), n_group=counts[group].sum()))
    results = pd.DataFrame(contingency)
    percentages = results.assign(
        percent_group_given_agreement=100 * results.n_psms / results.n_agreement.replace(0,np.nan),
        percent_group_given_agreement_defined=(100 * results.n_psms / results.n_agreement_defined.replace(0,np.nan)).where(results.group.isin(GROUPS)),
        percent_agreement_given_group=100 * results.n_psms / results.n_group.replace(0,np.nan))
    defined = percentages.loc[percentages.group.isin(GROUPS) & percentages.n_agreement_defined.gt(0)]
    check(records, 'Valid composition rows normalize to 100%', np.allclose(defined.groupby(['cohort','dataset','agreement']).percent_group_given_agreement_defined.sum(), 100))
    save(pd.DataFrame(cohorts), 'cohort_reconciliation')
    save(results, 'agreement_by_information_group_counts')
    save(percentages, 'agreement_by_information_group_percentages')
    return percentages, pd.DataFrame(cohorts)


def transitions(primary, metrics, records):
    wide = metrics.pivot(index=PAIR_KEY + ['family'],columns='strategy',values='state').reset_index()
    wide = wide.merge(primary[KEY + ['group']],on=KEY,validate='many_to_one')
    references = pd.read_table(F3 / 'analysis_summary.tsv').query('analytical_unit == "pair"').set_index(['dataset','strategy'])
    table, sensitivity = [], []
    for ds, study in wide.groupby('dataset', sort=True):
        for group in ALL_GROUPS + ['Overall']:
            cell = study if group == 'Overall' else study.loc[study.group.eq(group)]
            base = cell.Baseline.eq(TRUE)
            for strategy in STRATEGIES:
                enhanced = cell[strategy].eq(TRUE)
                flags = cell[KEY + ['family']].assign(recovery_n=(~base & enhanced).astype(int), recovery_d=(~base).astype(int),
                                                     loss_n=(base & ~enhanced).astype(int),loss_d=base.astype(int))
                gain, loss = int(flags.recovery_n.sum()), int(flags.loss_n.sum())
                stable = int((base & enhanced).sum())
                row = dict(dataset=ds, group=group, strategy=strategy, n_psms=cell.psm_id.nunique(), n_pairs=len(cell),
                           n_families=cell.family.nunique(), baseline_non_true_supported=int((~base).sum()), baseline_true_supported=int(base.sum()),
                           newly_true_supported=gain, lost_true_supported=loss, retained_true_supported=stable,
                           newly_alternative_supported=int((cell.Baseline.ne(ALT) & cell[strategy].eq(ALT)).sum()),
                           enhanced_true_supported=int(enhanced.sum()), enhanced_alternative_supported=int(cell[strategy].eq(ALT).sum()),
                           retention_pct=100*stable/int(base.sum()) if base.any() else np.nan,
                           net_true_supported_count=gain-loss, net_true_supported_proportion_pp=100*(gain-loss)/len(cell) if len(cell) else np.nan)
                for endpoint in ['recovery','loss']:
                    n, d = endpoint+'_n', endpoint+'_d'
                    cluster = flags.groupby('family')[[n,d]].sum().loc[lambda x: x[d].gt(0)]
                    psm = flags.groupby(['psm_id','family'])[[n,d]].sum().loc[lambda x: x[d].gt(0)]
                    psm = psm.assign(rate=psm[n]/psm[d])
                    psm_cluster = psm.groupby('family').rate.agg(['sum','size']).reindex(cluster.index)
                    denominator, numerator = int(cluster[d].sum()), int(cluster[n].sum())
                    pooled = 100*numerator/denominator if denominator else np.nan
                    psm_rate = 100*psm.rate.mean()
                    pooled_ci = psm_ci = (np.nan,np.nan)
                    status = 'zero denominator' if not denominator else 'sparse denominator or families'
                    if denominator >= 30 and len(cluster) >= 5 and 0 < numerator < denominator:
                        rng = np.random.default_rng(SEED)
                        draws = rng.multinomial(len(cluster),np.full(len(cluster),1/len(cluster)),size=BOOT)
                        sums = draws @ np.column_stack([cluster.to_numpy(),psm_cluster.to_numpy()])
                        pooled_ci = np.quantile(100*sums[:,0]/sums[:,1],[.025,.975])
                        if len(psm) >= 30:
                            psm_ci = np.quantile(100*sums[:,2]/sums[:,3],[.025,.975])
                        status = 'pointwise percentile interval'
                    elif denominator and numerator in (0,denominator):
                        status = 'boundary estimate, interval omitted'
                    row.update({f'{endpoint}_pct':pooled,f'{endpoint}_ci_low':pooled_ci[0],f'{endpoint}_ci_high':pooled_ci[1],
                                f'{endpoint}_families':len(cluster)})
                    common = dict(dataset=ds,group=group,strategy=strategy,endpoint=endpoint)
                    sensitivity.append(dict(**common, eligible_psms=len(psm),eligible_pairs=denominator,
                                            n_families=len(cluster), estimate_pct=psm_rate,ci_low=psm_ci[0],ci_high=psm_ci[1]))
                    if group in GROUPS + ['Overall','Zero theory'] or len(cell):
                        records.append(dict(record_type='interval',**common,status=status,denominator_pairs=denominator,
                                            event_pairs=numerator,n_families=len(cluster),estimate_pct=pooled,
                                            ci_low=pooled_ci[0],ci_high=pooled_ci[1],resamples=BOOT if np.isfinite(pooled_ci[0]) else 0,seed=SEED))
                table.append(row)
                if group == 'Overall':
                    ref = references.loc[ds,strategy]
                    check(records, f'Overall {strategy} matches reconstructed Figure 3 totals',
                          (len(cell), int(base.sum()), int(enhanced.sum()), int(cell[strategy].eq(ALT).sum()), gain, loss, gain-loss) ==
                          (ref.n, references.loc[ds,'Baseline'].true_supported, ref.true_supported,ref.alternative_supported,ref.gained,ref.lost,ref.net),
                          f'{gain:,} gained, {loss:,} lost, {gain-loss:,} net',ds)
    results = pd.DataFrame(table)
    fields = ['n_psms','n_pairs','baseline_non_true_supported','baseline_true_supported','newly_true_supported','lost_true_supported',
              'retained_true_supported','newly_alternative_supported','enhanced_true_supported','enhanced_alternative_supported','net_true_supported_count']
    overall = results.loc[results.group.eq('Overall')].set_index(['dataset','strategy'])[fields].sort_index()
    aggregated = results.loc[~results.group.eq('Overall')].groupby(['dataset','strategy'])[fields].sum()
    check(records, 'All groups including zero theory reconcile to overall', aggregated.equals(overall))
    check(records, 'Fixed conditional denominators across expansions', results.groupby(['dataset','group'])[
          ['n_pairs','baseline_non_true_supported','baseline_true_supported']].nunique().eq(1).all().all())
    save(results, 'recovery_loss_by_group')
    save(pd.DataFrame(sensitivity), 'psm_weighted_sensitivity')
    return results


def export(fig, stem):
    fig.savefig(OUT / f'{stem}.pdf')
    fig.savefig(OUT / f'{stem}.png',dpi=600)
    plt.close(fig)


def plot_composition(composition):
    fig = plt.figure(figsize=(178/25.4,85/25.4))
    diagram = fig.add_axes([.105,.25,.31,.53])
    diagram.set(xlim=(0,2),ylim=(0,2), xlabel='Theoretical SDI count', ylabel='Experimental SDI coverage')
    diagram.set_xticks([.5,1.5],['1–3','≥4'])
    diagram.set_yticks([.5,1.5],['≤20%','>20%'])
    diagram.tick_params(length=0)
    for row in range(2):
        for col in range(2):
            group = [['G1','G3'],['G2','G4']][row][col]
            diagram.add_patch(Rectangle((col,row),1,1,facecolor=COLORS[group],edgecolor='white',lw=.8))
            diagram.text(col+.5,row+.52,f'{group}\n{"Few" if col == 0 else "Many"} theoretical\n{"Low" if row == 0 else "High"} coverage',
                         ha='center',va='center', linespacing=1.3)
    diagram.set_title('Baseline classification',pad=7)
    for spine in diagram.spines.values():
        spine.set_visible(False)

    full = composition.query('cohort == "Figure 2 complete"')
    valid_only = not (full.loc[~full.group.isin(GROUPS),'percent_group_given_agreement'] >= 1).any()
    visible = GROUPS if valid_only else ALL_GROUPS
    col = 'percent_group_given_agreement_defined' if valid_only else 'percent_group_given_agreement'
    ax = fig.add_axes([.587, .205, .325, .66])
    ax.set_title(f'{DATASETS[0]} (top)  /  {DATASETS[1]} (bottom)', fontsize=8, pad=9)
    centers = np.arange(len(AGREEMENT))
    for center in centers[2:]:
        ax.add_patch(Rectangle((-.22, center-.41), 1.48, .82,
                               transform=ax.get_yaxis_transform(), facecolor='#F2F4F6',
                               edgecolor='none', clip_on=False, zorder=-1))
    for dataset_index, dataset in enumerate(DATASETS):
        rows = full.loc[full.dataset.eq(dataset)].set_index(['agreement', 'group'])
        for center, agreement in zip(centers, AGREEMENT):
            position = center + (dataset_index - .5) * .35
            widths = rows.loc[agreement, col].reindex(visible).to_numpy()
            np.testing.assert_allclose(widths.sum(), 100)
            left = 0
            for group, width in zip(visible, widths):
                ax.barh(position, width, left=left, height=.30, color=COLORS[group],
                        edgecolor='white', lw=.45, zorder=2)
                if width >= 9.5:
                    ax.text(left+width/2, position, f'{width:.0f}%', ha='center',
                            va='center', fontsize=7, zorder=3)
                left += width
            total = rows.loc[(agreement, 'G1'), 'n_agreement']
            ax.text(1.025, position, f'{total:,}', transform=ax.get_yaxis_transform(),
                    ha='left', va='center', fontsize=7.3)
    ax.text(1.025, 1.015, 'Total', transform=ax.transAxes, ha='left', va='bottom', fontsize=7.3)
    ax.set(xlim=(0, 100), ylim=(3.48, -.48), xlabel='PSM composition (%)')
    ax.set_yticks(centers, AGREEMENT)
    ax.tick_params(axis='y', length=0, pad=4)
    ax.set_xticks(range(0, 101, 25))
    ax.spines['left'].set_visible(False)
    fig.legend(handles=[Patch(facecolor=COLORS[g], label=g) for g in visible],
               loc='lower center',bbox_to_anchor=(.5,.008),ncol=len(visible),frameon=False,
               handlelength=1.2,columnspacing=1.5)
    export(fig,'Fig3A_diagnostic_information_stratification')


def plot_transitions(results):
    fig, axes = plt.subplots(2,2,figsize=(178/25.4,121/25.4))
    fig.subplots_adjust(left=.105,right=.975,bottom=.16,top=.94,wspace=.25,hspace=.50)
    results = results.loc[results.group.isin(GROUPS)].set_index(['dataset','group','strategy'])
    for i, (endpoint,title,denominator) in enumerate([
        ('recovery','Recovery rate (%)','baseline_non_true_supported'),
        ('loss','Loss rate (%)','baseline_true_supported')]):
        hi = results[endpoint+'_pct'].max()
        limit = min(100,max(5,np.ceil(hi*1.12/5)*5))
        for j, ds in enumerate(DATASETS):
            ax = axes[i,j]
            rows = results.loc[ds]
            x = np.arange(len(GROUPS))
            for k,strategy in enumerate(STRATEGIES):
                s = rows.xs(strategy,level='strategy').loc[GROUPS]
                values = s[endpoint+'_pct'].to_numpy()
                xx = x+(k-1)*.295
                available = np.isfinite(values)
                ax.bar(xx[available],values[available],width=.24,color=ROUTES[strategy],zorder=2)
                for xc, val in zip(xx, values):
                    text = f'{val:.1f}' if np.isfinite(val) else 'NA'
                    y = val if np.isfinite(val) else 0
                    ax.annotate(text, (xc,y), xytext=((k-1)*1.5, 8 if k == 1 else 3), textcoords='offset points',
                                ha='center',va='bottom',fontsize=7)
            baseline_n = rows.xs('T',level='strategy').loc[GROUPS,denominator]
            ax.set(xlim=(-.5,3.5),ylim=(0,limit),ylabel=title if j==0 else '')
            ax.set_xticks(x,[f'{g}\n{n:,}' for g,n in zip(GROUPS,baseline_n)])
            ax.set_xlabel('Baseline group and eligible pair count',labelpad=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            ax.grid(axis='y',color='#E6E6E6',linewidth=.5,zorder=0)
            ax.tick_params(length=2.5)
            if i == 0:
                ax.set_title(ds,pad=6)
    fig.legend(handles=[Patch(facecolor=ROUTES[s],label=s) for s in STRATEGIES],
               loc='lower center',bbox_to_anchor=(.5,.014),ncol=3,frameon=False,handlelength=1.2,columnspacing=1.7)
    export(fig,'Fig3F_group_specific_evidence_recovery_loss')


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'font.weight':'normal','axes.titleweight':'normal',
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.6,
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    records=[]
    primary, keys, metrics, _ = audited_inputs(records)
    composition_table, _ = composition(primary, keys, records)
    results = transitions(primary, metrics, records)
    save(pd.DataFrame(records),'statistical_validation')
    plot_composition(composition_table)
    plot_transitions(results)


if __name__ == '__main__':
    main()
