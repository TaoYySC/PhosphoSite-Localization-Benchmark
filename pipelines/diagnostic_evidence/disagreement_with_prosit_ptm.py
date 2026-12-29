#!/usr/bin/env python3
"""Rebuild the Figure 2 panels with Prosit-PTM added as a tenth method.

Disagreement classes use the number of the ten methods that vote for the same
complete isoform: Full = 10, Dominant = 8-9, Partial = 6-7, Strong <= 5.
The common cohort is still the audited nine-method cohort (Prosit-PTM covers all
of it), and every method-independent quantity (SDI counts, coverage, geometry,
candidate distance, pairwise evidence) is reused unchanged from ``two_dataset_v1``.
The old result directories and ``Figure1_Individual_Plots/backup`` are never modified.
"""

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
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = DATA
F2 = ROOT / 'results/manuscript_figures/main/Figure2_SpectralEvidence'
OLD = F2 / 'two_dataset_v1'
NEW = F2 / 'two_dataset_v1_with_prosit_ptm'
INTRINSIC = F2 / 'intrinsic_experimental_reconstruction_20261204'
EVAL = (ROOT / 'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm'
        / 'plot_data/psm_evaluation_with_prosit_ptm.parquet')
PAIRWISE = ROOT / 'results/pairwise_diagnostic_information_v1'
RELIABLE = PAIRWISE / 'figure2_def/reliable_direction'
TARGET = ROOT / 'Figure1_Individual_Plots/backup_with_Prosit-PTM'
BACKUP = ROOT / 'Figure1_Individual_Plots/backup'
PLOTS = NEW / 'individual_plots'

DATASETS = ('PXD000138', 'PXD031171')
KEY = ['dataset', 'psm_id']
METHODS9 = ['PhosphoRS', 'AScorePro', 'PTMProphet', 'LuciPHOr2', 'DeepFLR',
            'DeepMS2-phospho', 'PhosSight', 'DeepRescore2', 'MaxQuant']
NEWMETHOD = 'Prosit-PTM'
METHODS10 = METHODS9 + [NEWMETHOD]
CL = ['Full consensus', 'Dominant consensus', 'Partial disagreement', 'Strong disagreement']
SHORT = ['Full', 'Dominant', 'Partial', 'Strong']
CATEGORIES = ['No observed SDIs', 'Insufficient or ambiguous', 'Alternative-supported', 'True-supported']
CHECKS = []


def classify10(votes):
    return np.select([votes.eq(10), votes.ge(8), votes.ge(6)], CL[:3], default=CL[3])


def classify9(votes):
    return np.select([votes.eq(9), votes.ge(7), votes.ge(5)], CL[:3], default=CL[3])


def check(name, passed, detail=''):
    assert passed, (name, detail)
    CHECKS.append(dict(check=name, passed=True, detail=detail))
    print('PASS', name, detail, flush=True)


def max_votes(frame):
    return frame.apply(lambda row: max(Counter(row).values()), axis=1)


# --------------------------------------------------------------------------- data
def build_votes(q):
    ev = pd.read_parquet(EVAL, columns=KEY + ['method', 'predicted_sites', 'is_correct', 'common_evaluable',
                                              'method_evaluable', 'prediction_state', 'truth_sites'],
                         filters=[('dataset', 'in', list(DATASETS))])
    valid = ev[ev.common_evaluable & ev.method_evaluable]
    pred = valid.pivot(index=KEY, columns='method', values='predicted_sites')[METHODS10]
    correct = valid.pivot(index=KEY, columns='method', values='is_correct')[METHODS10].astype(float)
    check('ten calls exist for every common PSM', pred.notna().all().all() and len(pred) == len(q) == 98873)
    votes = pd.DataFrame({'votes10': max_votes(pred), 'votes9': max_votes(pred[METHODS9]),
                          'fraction10': correct.mean(axis=1), 'fraction9': correct[METHODS9].mean(axis=1)})
    merged = q[KEY + ['max_candidate_votes', 'disagreement_class', 'fraction_methods_correct']].merge(
        votes.reset_index(), on=KEY, validate='1:1')
    check('nine-method votes and classes reproduce two_dataset_v1',
          merged.votes9.eq(merged.max_candidate_votes).all() and
          (classify9(merged.votes9) == merged.disagreement_class).all())
    check('nine-method fraction correct reproduces two_dataset_v1',
          np.allclose(merged.fraction9, merged.fraction_methods_correct))
    merged['new_class'] = classify10(merged.votes10)
    return ev, valid, merged


def load_frames():
    frames = {}
    for name in ['psm_sdi_metrics', 'selected_minimum_count_pairs', 'psm_geometry']:
        frames[name] = pd.read_parquet(OLD / f'plot_data/{name}.parquet')
        check(f'{name} has the 98,873 common PSMs', len(frames[name]) == 98873 and
              frames[name].groupby('dataset').size().reindex(DATASETS).tolist() == [66945, 31928])
    return frames


def relabel(frames, votes):
    lookup = votes.set_index(KEY)
    out = {}
    for name, frame in frames.items():
        frame = frame.copy()
        index = pd.MultiIndex.from_frame(frame[KEY])
        frame['disagreement_class'] = lookup.new_class.reindex(index).to_numpy()
        if 'max_candidate_votes' in frame:
            frame['max_candidate_votes'] = lookup.votes10.reindex(index).to_numpy().astype(float)
        if 'fraction_methods_correct' in frame:
            frame['fraction_methods_correct'] = lookup.fraction10.reindex(index).to_numpy()
        assert frame.disagreement_class.notna().all()
        frame.to_parquet(NEW / f'plot_data/{name}.parquet', index=False)
        out[name] = frame
    return out


def write_tables(q, h, valid, votes):
    def table(name, frame):
        frame.to_csv(NEW / 'tables' / name, index=False, na_rep='NA')
    counts = q.groupby(['dataset', 'disagreement_class']).size().rename('psms').reset_index()
    counts['common_psms'] = counts.dataset.map(q.groupby('dataset').size())
    counts['fraction'] = counts.psms / counts.common_psms
    table('localization_disagreement_by_dataset.csv', counts)
    check('class counts cover the cohort', counts.groupby('dataset').psms.sum().tolist() == [66945, 31928])

    cls = votes[KEY + ['new_class']].rename(columns={'new_class': 'disagreement_class'})
    acc = valid.merge(cls, on=KEY, validate='many_to_one')
    acc = acc.groupby(['dataset', 'method', 'disagreement_class']).agg(
        psms=('psm_id', 'size'), correct=('is_correct', 'sum')).reset_index()
    acc['accuracy'] = acc.correct / acc.psms
    table('accuracy_across_disagreement_levels.csv', acc)
    # Independent reproduction of the audited nine-method accuracy table under the old classes.
    old_cls = votes[KEY].assign(disagreement_class=classify9(votes.votes9))
    again = valid[valid.method.isin(METHODS9)].merge(old_cls, on=KEY, validate='many_to_one')
    again = again.groupby(['dataset', 'method', 'disagreement_class']).agg(
        psms=('psm_id', 'size'), correct=('is_correct', 'sum')).reset_index()
    old = pd.read_csv(OLD / 'tables/accuracy_across_disagreement_levels.csv')
    compare = again.merge(old, on=['dataset', 'method', 'disagreement_class'], suffixes=('', '_old'), validate='1:1')
    check('old-class accuracy table reproduced from the ten-method evaluation',
          len(compare) == 72 and compare.psms.eq(compare.psms_old).all() and
          compare.correct.eq(compare.correct_old).all())

    bins = ['0', '1–2', '3–4', '≥5']
    q = q.copy()
    q['minimum_sdi_bin'] = pd.cut(q.minimum_pairwise_sdi_count, [-1, 0, 2, 4, np.inf], labels=bins)
    d3 = q.groupby(['dataset', 'disagreement_class', 'minimum_sdi_bin'], observed=False).size().rename('psms').reset_index()
    d3['group_total'] = d3.groupby(['dataset', 'disagreement_class']).psms.transform('sum')
    d3['percent'] = d3.psms / d3.group_total * 100
    table('D3_minimum_pairwise_sdi_distribution.csv', d3)

    e2 = h.groupby(['dataset', 'disagreement_class']).agg(
        psms=('psm_id', 'size'), theoretical=('theoretical_sdi_count', 'sum'),
        detected=('observed_sdi_count', 'sum')).reset_index()
    e2['undetected'] = e2.theoretical - e2.detected
    e2['detected_fraction'] = e2.detected / e2.theoretical
    table('E2_detected_undetected_sdi.csv', e2)

    distance = pd.read_csv(INTRINSIC / 'tables/D1_candidate_distance_psm.csv', low_memory=False)
    distance = distance[distance.dataset.isin(DATASETS)]
    distance = distance.drop(columns='disagreement_class').merge(cls, on=KEY, validate='1:1')
    check('candidate distance covers the cohort', len(distance) == 98873)
    table('D1_candidate_distance_psm.csv', distance)
    return acc


# --------------------------------------------------------------------------- Figure 2F
def baseline_groups(h):
    theory, coverage = h.theoretical_sdi_count, h.sdi_coverage
    groups = ['G1', 'G2', 'G3', 'G4']
    return np.select([theory.between(1, 3) & coverage.le(.2), theory.between(1, 3) & coverage.gt(.2),
                      theory.ge(4) & coverage.le(.2), theory.ge(4) & coverage.gt(.2), theory.eq(0)],
                     groups + ['Zero theory'], default='Undefined')


def composition_table(h, classes):
    agreement = ['Full', 'Dominant', 'Partial', 'Strong']
    all_groups = ['G1', 'G2', 'G3', 'G4', 'Zero theory', 'Undefined', 'Unavailable']
    frame = h[['dataset', 'psm_id']].copy()
    frame['agreement'] = pd.Series(classes, index=h.index).str.split().str[0]
    frame['group'] = baseline_groups(h)
    rows = []
    for dataset in DATASETS:
        cell = frame[frame.dataset.eq(dataset)]
        counts = pd.crosstab(cell.agreement, cell.group).reindex(index=agreement, columns=all_groups, fill_value=0)
        for a in agreement:
            for g in all_groups:
                rows.append(dict(dataset=dataset, cohort='Figure 2 complete', agreement=a, group=g,
                                 n_psms=counts.loc[a, g], n_agreement=counts.loc[a].sum(),
                                 n_agreement_defined=counts.loc[a, all_groups[:4]].sum()))
    out = pd.DataFrame(rows)
    out['percent_group_given_agreement'] = 100 * out.n_psms / out.n_agreement.replace(0, np.nan)
    out['percent_group_given_agreement_defined'] = (
        100 * out.n_psms / out.n_agreement_defined.replace(0, np.nan)).where(out.group.isin(all_groups[:4]))
    return out


def figure2f(h_new, h_old_classes):
    spec = importlib.util.spec_from_file_location('stratification_build',
                                                  Path(__file__).resolve().parents[1] / 'evidence_recovery/archived/stratification_build.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    reference = pd.read_csv(ROOT / 'Figure3_Stratification_and_Recovery/agreement_by_information_group_counts.tsv', sep='\t')
    reference = reference[reference.cohort.eq('Figure 2 complete')].set_index(['dataset', 'agreement', 'group']).n_psms
    old = composition_table(h_new, h_old_classes).set_index(['dataset', 'agreement', 'group']).n_psms
    check('baseline-group composition reproduces the published nine-method Figure 2F counts',
          old.reindex(reference.index).eq(reference).all())
    table = composition_table(h_new, h_new.disagreement_class.to_numpy())
    table.to_csv(NEW / 'tables/F_baseline_group_composition.csv', index=False)
    check('composition rows are normalized', np.allclose(
        table[table.group.isin(['G1', 'G2', 'G3', 'G4'])].groupby(['dataset', 'agreement'])
        .percent_group_given_agreement_defined.sum(), 100))
    build.OUT = PLOTS
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'font.weight': 'normal',
                         'axes.titleweight': 'normal', 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'axes.linewidth': .6, 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white'})
    build.plot_composition(table)
    plt.rcdefaults()


# --------------------------------------------------------------------------- Figure 2G / SuppFigure 2F
def strict(frame):
    return (frame['confident_vote'] & frame['winner_intensity'].ge(3 * frame['loser_intensity'])
            & frame['margin_TIC'].ge(1))


def prosit_error_rows(ev):
    classes = pd.read_csv(PAIRWISE / 'psm_classes.tsv.gz', sep='\t', usecols=KEY + ['phosphate_count'])
    cohort = ev[ev.method.eq(NEWMETHOD)].merge(classes, on=KEY, validate='1:1')
    check('pairwise-evidence cohort is single-phosphorylation and fully covered by Prosit-PTM',
          len(cohort) == len(classes) == 91774 and cohort.phosphate_count.eq(1).all())
    valid = cohort.prediction_state.eq('valid_unique')
    wrong = cohort[valid & ~cohort.is_correct.astype(bool)].copy()
    check('wrong Prosit-PTM calls differ from truth', (wrong.predicted_sites.astype(str) != wrong.truth_sites.astype(str)).all()
          and not wrong.predicted_sites.astype(str).str.contains(';').any())
    truth_pairs = pd.read_csv(PAIRWISE / 'truth_pairwise_T_O.tsv.gz', sep='\t',
                              usecols=KEY + ['isomer_pair_id', 'truth', 'alternative', 'O_truth', 'O_alternative',
                                             'truth_pair_class'], dtype={'truth': str, 'alternative': str})
    wrong['alternative'] = wrong.predicted_sites.astype(str)
    rows = wrong.merge(truth_pairs, on=KEY + ['alternative'], validate='1:1')
    check('every Prosit-PTM error maps to one legal truth-alternative pair',
          len(rows) == len(wrong) and rows.truth.eq(rows.truth_sites.astype(str)).all())
    errors = pd.DataFrame({'dataset': rows.dataset, 'Method': NEWMETHOD, 'psm_id': rows.psm_id,
                           'isomer_pair_id': rows.isomer_pair_id,
                           'Observed_SDI_count': rows.O_truth + rows.O_alternative})
    denominators = cohort.assign(valid=valid).groupby('dataset').agg(
        cohort_psms=('psm_id', 'size'), valid_unique=('valid', 'sum')).reset_index()
    denominators['wrong_total'] = denominators.dataset.map(errors.groupby('dataset').size())
    denominators['Method'] = NEWMETHOD
    return errors, denominators


def error_tables(ev):
    old = pd.read_csv(PAIRWISE / 'figure2_error_pairs.tsv.gz', sep='\t', usecols=[
        'Dataset', 'Method', 'PSM_ID', 'Candidate_pair_ID', 'Observed_SDI_count']).rename(columns={
        'Dataset': 'dataset', 'PSM_ID': 'psm_id', 'Candidate_pair_ID': 'isomer_pair_id'})
    new, new_denominators = prosit_error_rows(ev)
    heldout = pd.read_parquet(RELIABLE / 'heldout_candidate_pairs.parquet', columns=[
        'dataset', 'psm_id', 'isomer_pair_id', 'confident_vote', 'winner_true', 'winner_intensity',
        'loser_intensity', 'margin_TIC'])
    pair_key = ['dataset', 'psm_id', 'isomer_pair_id']
    errors = pd.concat([old, new], ignore_index=True)
    scored = errors.merge(heldout, on=pair_key, how='left', validate='m:1')
    observed = scored.Observed_SDI_count.gt(0)
    check('directional evidence is available for every error pair with observed SDIs',
          scored.loc[observed, 'confident_vote'].notna().all())
    scored.loc[~observed, ['confident_vote', 'winner_true']] = np.nan
    detected = scored.loc[observed].copy()
    for column in ['confident_vote', 'winner_true']:
        detected[column] = detected[column].astype(bool)
    scored['category'] = CATEGORIES[0]
    scored.loc[observed, 'category'] = np.select([
        detected.confident_vote & detected.winner_true, detected.confident_vote & ~detected.winner_true],
        [CATEGORIES[3], CATEGORIES[2]], default=CATEGORIES[1])
    scored['stricter_true_supported'] = False
    scored.loc[observed, 'stricter_true_supported'] = strict(detected) & detected.winner_true
    scored[['dataset', 'Method', 'psm_id', 'isomer_pair_id', 'Observed_SDI_count', 'category',
            'stricter_true_supported']].to_csv(NEW / 'tables/F_error_pairs_classified.tsv.gz', sep='\t', index=False)

    reference = pd.read_csv(PAIRWISE / 'method_error_counts.tsv', sep='\t').rename(columns={'method': 'Method'})
    reference = reference[['dataset', 'Method', 'cohort_psms', 'valid_unique', 'wrong_total']]
    denominators = pd.concat([reference, new_denominators[reference.columns]], ignore_index=True)
    denominators = denominators.set_index(['dataset', 'Method'])
    index = pd.MultiIndex.from_product([DATASETS, METHODS10, CATEGORIES], names=['dataset', 'Method', 'category'])
    counts = (scored.groupby(['dataset', 'Method', 'category']).size().reindex(index, fill_value=0)
              .rename('n').reset_index().merge(denominators.reset_index(), on=['dataset', 'Method'], validate='m:1'))
    check('four evidence categories sum to every method wrong total',
          counts.groupby(['dataset', 'Method']).n.sum().eq(denominators.wrong_total.reindex(
              counts.groupby(['dataset', 'Method']).n.sum().index)).all())
    counts['percent_of_errors'] = 100 * counts.n / counts.wrong_total
    counts['percent_of_evaluable_PSMs'] = 100 * counts.n / counts.valid_unique
    old_counts = pd.read_csv(ROOT / 'results/pairwise_diagnostic_information_v1/figure2_ef/F_method_counts.tsv', sep='\t')
    again = counts[counts.Method.isin(METHODS9)].merge(old_counts, on=['dataset', 'Method', 'category'],
                                                        suffixes=('', '_old'), validate='1:1')
    check('nine-method per-category error counts reproduce the published table',
          len(again) == 72 and again.n.eq(again.n_old).all() and again.wrong_total.eq(again.wrong_total_old).all())
    counts.to_csv(NEW / 'tables/F_method_counts.tsv', sep='\t', index=False)

    scored['original_true'] = scored.category.eq(CATEGORIES[3])
    def summarize(frame):
        out = frame.groupby('dataset').agg(original=('original_true', 'sum'),
                                           stricter=('stricter_true_supported', 'sum'), errors=('psm_id', 'size'))
        out['original_percent_of_errors'] = 100 * out.original / out.errors
        out['stricter_percent_of_errors'] = 100 * out.stricter / out.errors
        out['stricter_percent_retained'] = 100 * out.stricter / out.original
        return out.loc[list(DATASETS)]
    nine = summarize(scored[scored.Method.isin(METHODS9)])
    check('nine-method threshold-sensitivity counts reproduce the published values',
          nine.original.tolist() == [16187, 8500] and nine.stricter.tolist() == [13226, 5264])
    ten = summarize(scored)
    ten.to_csv(NEW / 'tables/E3_threshold_sensitivity.tsv', sep='\t')
    return counts, ten


# --------------------------------------------------------------------------- plots
def heatmaps(acc):
    out = {}
    for dataset, panel in zip(DATASETS, ['SuppFigure2A', 'SuppFigure2B']):
        matrix = (acc[acc.dataset.eq(dataset)].pivot(index='method', columns='disagreement_class',
                                                     values='accuracy').reindex(index=METHODS10, columns=CL) * 100)
        with plt.rc_context({'font.size': 9, 'pdf.fonttype': 42}):
            fig, ax = plt.subplots(figsize=(5.2, 4.0), layout='constrained')
            image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=100, aspect='auto')
            ax.set_xticks(range(4), SHORT)
            ax.set_yticks(range(len(METHODS10)), METHODS10)
            ax.set_title(dataset)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i in range(len(METHODS10)):
                for j in range(4):
                    value = matrix.iloc[i, j]
                    ax.text(j, i, f'{value:.1f}', ha='center', va='center',
                            color='white' if value > 80 else '#202B33')
            colorbar = fig.colorbar(image, ax=ax, label='Localization accuracy (%)')
            colorbar.outline.set_visible(False)
            for suffix in ('.png', '.pdf'):
                fig.savefig(PLOTS / f'{panel}{suffix}', dpi=600, facecolor='white')
            plt.close(fig)
    return out


def draw_panels(ten_counts, ten_sensitivity, acc):
    import pipelines.diagnostic_evidence.plot_combined_cleavage_density as cleavage
    import pipelines.diagnostic_evidence.plot_combined_detected_sdi as detected
    import pipelines.diagnostic_evidence.plot_combined_disagreement_distribution as distribution
    import pipelines.diagnostic_evidence.plot_combined_localization_errors as errors
    import pipelines.diagnostic_evidence.plot_combined_minimum_sdi_distribution as minimum
    import pipelines.diagnostic_evidence.plot_combined_nearest_candidate_distance as nearest
    import pipelines.diagnostic_evidence.plot_combined_true_supported_threshold as threshold

    distribution.SOURCE = NEW / 'tables/localization_disagreement_by_dataset.csv'
    distribution.OUTPUT = PLOTS / 'Figure2A'
    distribution.main()
    for metric, label, stem in [('mean_pair_jaccard', 'Mean pairwise Jaccard', 'Figure2B'),
                                ('mean_cleavage_density', 'Diagnostic cleavage density', 'Figure2C')]:
        cleavage.plot_metric(metric, label, PLOTS / stem, source=NEW / 'plot_data/psm_geometry.parquet')
    minimum.SOURCE = NEW / 'tables/D3_minimum_pairwise_sdi_distribution.csv'
    minimum.OUTPUT = PLOTS / 'Figure2D'
    minimum.main()
    detected.SOURCE = NEW / 'tables/E2_detected_undetected_sdi.csv'
    detected.OUTPUT = PLOTS / 'Figure2E'
    detected.main()
    errors.SOURCE = NEW / 'tables/F_method_counts.tsv'
    errors.OUTPUT = PLOTS / 'Figure2G'
    errors.METHODS = tuple(METHODS10)
    errors.HEIGHT_MM = 152
    errors.main()
    nearest.SOURCE = NEW / 'tables/D1_candidate_distance_psm.csv'
    nearest.OUTPUT = PLOTS / 'SuppFigure2C'
    nearest.main()
    cleavage.plot_metric('mean_pairwise_sdi_coverage', 'Mean pairwise SDI coverage', PLOTS / 'SuppFigure2D',
                         source=NEW / 'plot_data/psm_sdi_metrics.parquet', show_counts=True)
    threshold.SOURCE = NEW / 'tables/E3_threshold_sensitivity.tsv'
    threshold.OUTPUT = PLOTS / 'SuppFigure2F'
    largest = int(max(ten_sensitivity.original.max(), ten_sensitivity.stricter.max()))
    threshold.XMAX = int(np.ceil(largest * 1.18 / 1000) * 1000)
    threshold.main()
    heatmaps(acc)


def copy_outputs():
    TARGET.mkdir(exist_ok=True)
    for stem, name in [('Figure2A', 'Figure2A'), ('Figure2B', 'Figure2B'), ('Figure2C', 'Figure2C'),
                       ('Figure2D', 'Figure2D'), ('Figure2E', 'Figure2E'),
                       ('Fig3A_diagnostic_information_stratification', 'Figure2F'),
                       ('Figure2G', 'Figure2G'), ('SuppFigure2A', 'SuppFigure2A'), ('SuppFigure2B', 'SuppFigure2B'),
                       ('SuppFigure2C', 'SuppFigure2C'), ('SuppFigure2D', 'SuppFigure2D'),
                       ('SuppFigure2F', 'SuppFigure2F')]:
        for suffix in ('.png', '.pdf', '.svg'):
            source = PLOTS / f'{stem}{suffix}'
            if source.exists():
                shutil.copy2(source, TARGET / f'{name}{suffix}')
    # Panels that depend on neither the vote classes nor the method set stay identical.
    for name in ('SuppFigure2G', 'SuppFigure2H'):
        for suffix in ('.png', '.pdf', '.svg'):
            source = BACKUP / f'{name}{suffix}'
            if source.exists():
                shutil.copy2(source, TARGET / f'{name}{suffix}')


def main():
    for folder in ['plot_data', 'tables', 'individual_plots', 'configs', 'audits', 'scripts']:
        (NEW / folder).mkdir(parents=True, exist_ok=True)
    frames = load_frames()
    ev, valid, votes = build_votes(frames['psm_sdi_metrics'])
    old_votes = votes.set_index(KEY).votes9.reindex(
        pd.MultiIndex.from_frame(frames['selected_minimum_count_pairs'][KEY]))
    old_classes = classify9(pd.Series(old_votes.to_numpy()))
    new = relabel(frames, votes)
    acc = write_tables(new['psm_sdi_metrics'], new['selected_minimum_count_pairs'], valid, votes)
    counts, sensitivity = error_tables(ev)
    figure2f(new['selected_minimum_count_pairs'], old_classes)
    draw_panels(counts, sensitivity, acc)
    copy_outputs()
    config = dict(methods=METHODS10, new_method=NEWMETHOD, classes=CL,
                  vote_cutoffs='10 / 8–9 / 6–7 / ≤5', common_cohort='nine-method common evaluable cohort (66,945 / 31,928 PSMs)',
                  unchanged_inputs='SDI metrics, selected pairs, geometry, candidate distance, pairwise evidence '
                                   'reused from two_dataset_v1 / pairwise_diagnostic_information_v1',
                  target=str(TARGET))
    (NEW / 'configs/analysis_config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    pd.DataFrame(CHECKS).to_csv(NEW / 'audits/validation_checks.csv', index=False)
    shutil.copy2(__file__, NEW / 'scripts' / Path(__file__).name)
    print('COMPLETE', NEW, flush=True)


if __name__ == '__main__':
    main()
