"""Summarize the frozen Stage 3/4 pairwise intact-ion evidence ledger."""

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

import numpy as np
import pandas as pd

OUTPUT = DATA / "results/pairwise_diagnostic_information_v1"
RESULTS = OUTPUT.parent
SHARED = RESULTS / 'shared_failure_analysis'
THEORY = SHARED / '03_theoretical_features'
OBSERVED = SHARED / '04_spectral_evidence/full'
PREDICTIONS = RESULTS / 'nine_method_benchmark/input_revision/psm_prediction_tables'
PAIR_KEY = ['psm_id', 'isomer_pair_id']
COHORT = ['dataset', 'phosphate_count']
METHODS = ['PhosphoRS', 'AScorePro', 'PTMProphet', 'LuciPHOr2', 'DeepFLR',
           'DeepMS2-phospho', 'PhosSight', 'DeepRescore2', 'MaxQuant']


def read_tsv(path, columns):
    return pd.read_csv(path, sep='\t', usecols=columns, keep_default_na=False, low_memory=False)


def save(frame, filename):
    frame.to_csv(OUTPUT / filename, sep='\t', index=False, na_rep='NA')


def load_predictions(datasets):
    frames = []
    for dataset in datasets:
        predictions = pd.read_csv(PREDICTIONS / f'{dataset}_psm_predictions.csv',
                                  dtype=str, keep_default_na=False)
        evaluable = pd.read_csv(PREDICTIONS / 'metadata' / f'{dataset}_method_evaluable.csv',
                                dtype=str, keep_default_na=False).set_index('psm_id')
        assert predictions['psm_id'].is_unique and evaluable.index.is_unique
        for method in METHODS:
            predictions[method] = predictions[method].where(
                predictions['psm_id'].map(evaluable[method]).str.lower().eq('true'), '')
        frames.append(predictions[['psm_id', 'verified_truth_sites', *METHODS]])
    return pd.concat(frames, ignore_index=True)


def position_set(value):
    return ';'.join(str(site) for site in sorted(map(int, str(value).split(';'))))


def main():
    metadata = read_tsv(THEORY / 'theoretical_psm_features.tsv', [
        'psm_id', 'theoretical_peptide_key', 'phosphate_count', 'isomer_pair_count',
        'candidate_site_count'])
    psm = read_tsv(OBSERVED / 'experimental_psm_features.tsv', [
        'dataset', 'psm_id', 'theoretical_peptide_key', 'feature_status',
        'fragmentation_mode', 'min_pairwise_observed_sdi_coverage'])
    psm = psm.merge(metadata, on=['psm_id', 'theoretical_peptide_key'], validate='1:1')
    assert psm['feature_status'].eq('success').all()
    predictions = load_predictions(psm['dataset'].unique())
    psm = psm.merge(predictions, on='psm_id', how='left', validate='1:1')
    assert psm['verified_truth_sites'].notna().all()
    psm['truth'] = psm['verified_truth_sites'].map(position_set)
    template = read_tsv(THEORY / 'theoretical_sdi_pairs.tsv.gz', [
        'theoretical_peptide_key', 'isomer_pair_id', 'isomer_a', 'isomer_b',
        'positions_a', 'positions_b', 'discriminating_ion_count', 'discriminating_cleavage_count'])
    assert template['isomer_pair_id'].is_unique
    pairs = psm[['dataset', 'psm_id', 'theoretical_peptide_key', 'phosphate_count', 'truth']].merge(
        template, on='theoretical_peptide_key').rename(columns={'discriminating_ion_count': 'T'})
    actual = pairs.groupby('psm_id').size().reindex(psm['psm_id'], fill_value=0).to_numpy()
    assert np.array_equal(actual, psm['isomer_pair_count'].to_numpy())
    matches = read_tsv(OBSERVED / 'experimental_sdi_matches.tsv.gz', PAIR_KEY + [
        'candidate_isomer_id', 'cleavage_position', 'ion_series', 'experimental_peak_index',
        'ambiguity_status'])
    matches = matches.loc[matches['ambiguity_status'].eq('unique')]
    sides = matches.drop_duplicates(PAIR_KEY + ['candidate_isomer_id', 'cleavage_position', 'ion_series'])
    side_counts = sides.groupby(PAIR_KEY + ['candidate_isomer_id'], sort=False).size().rename('count')
    assert not matches.duplicated(PAIR_KEY + ['experimental_peak_index']).any()
    assert not sides[PAIR_KEY].drop_duplicates().merge(pairs[PAIR_KEY], on=PAIR_KEY,
        how='left', indicator=True)['_merge'].ne('both').any()
    for side in ('a', 'b'):
        pairs[f'O_{side}'] = side_counts.reindex(pd.MultiIndex.from_frame(
            pairs[PAIR_KEY + [f'isomer_{side}']]), fill_value=0).to_numpy()
    pairs['O'] = pairs['O_a'] + pairs['O_b']
    assert pairs['O'].le(pairs['T']).all()
    pairs['coverage'] = pairs['O'].div(pairs['T'].where(pairs['T'].gt(0)))
    pairs['pair_class'] = np.select([pairs['T'].eq(0), pairs['O'].eq(0),
        pairs['O_a'].gt(0) & pairs['O_b'].gt(0)], ['T0', 'O0', 'both_sides'], default='one_side')
    pairs['observed_pair'] = pairs['O'].gt(0)
    pairs['theoretical_pair'] = pairs['T'].gt(0)
    summary = pairs.groupby('psm_id').agg(
        n_pairs_with_T=('theoretical_pair', 'sum'), n_pairs_with_O=('observed_pair', 'sum'),
        min_coverage_defined_pairs=('coverage', 'min'))
    psm = psm.merge(summary, on='psm_id', how='left', validate='1:1')
    total = psm['isomer_pair_count']
    observed = psm['n_pairs_with_O']
    psm['psm_class'] = np.select([total.eq(0), psm['n_pairs_with_T'].eq(0), observed.eq(0),
        observed.eq(total)], ['single_isomer', 'T0_all_pairs', 'O0_all_pairs', 'O_all_pairs'],
        default='O_some_pairs')
    truth_pairs = pairs.loc[pairs['positions_a'].astype(str).eq(pairs['truth']) |
                            pairs['positions_b'].astype(str).eq(pairs['truth'])].copy()
    assert np.array_equal(truth_pairs.groupby('psm_id').size().reindex(psm['psm_id'], fill_value=0),
                          np.maximum(0, psm['isomer_pair_count'].map(
                              lambda count: (int(np.sqrt(1 + 8 * count)) - 1) // 2)))
    truth_on_a = truth_pairs['positions_a'].astype(str).eq(truth_pairs['truth'])
    truth_pairs['alternative'] = np.where(truth_on_a, truth_pairs['positions_b'], truth_pairs['positions_a']).astype(str)
    truth_pairs['O_truth'] = np.where(truth_on_a, truth_pairs['O_a'], truth_pairs['O_b'])
    truth_pairs['O_alternative'] = truth_pairs['O'] - truth_pairs['O_truth']
    truth_pairs['truth_pair_class'] = np.select([truth_pairs['T'].eq(0), truth_pairs['O'].eq(0),
        truth_pairs['O_truth'].gt(0) & truth_pairs['O_alternative'].gt(0), truth_pairs['O_truth'].gt(0)],
        ['T0', 'O0', 'both_sides', 'truth_only'], default='alternative_only')
    truth_pairs['has_truth_support'] = truth_pairs['O_truth'].gt(0)
    truth_summary = truth_pairs.groupby('psm_id').agg(
        n_truth_pairs=('alternative', 'size'),
        n_truth_pairs_with_O=('observed_pair', 'sum'),
        n_truth_pairs_supporting_truth=('has_truth_support', 'sum'),
        min_truth_pair_coverage=('coverage', 'min'))
    psm = psm.merge(truth_summary, on='psm_id', how='left', validate='1:1')
    psm['truth_support_class'] = np.select([
        psm['isomer_pair_count'].eq(0), psm['n_truth_pairs_supporting_truth'].eq(0),
        psm['n_truth_pairs_supporting_truth'].eq(psm['n_truth_pairs'])],
        ['single_isomer', 'no_truth_pairs', 'all_truth_pairs'], default='some_truth_pairs')
    error_counts = []
    error_details = []
    for method in METHODS:
        evaluated = psm[['dataset', 'psm_id', 'phosphate_count', 'truth', method]].copy()
        evaluated['valid'] = evaluated[method].str.fullmatch(r'\d+(;\d+)*')
        evaluated['prediction'] = evaluated[method].where(evaluated['valid']).map(position_set, na_action='ignore')
        wrong = evaluated['valid'] & evaluated['prediction'].ne(evaluated['truth'])
        errors = evaluated.loc[wrong, ['psm_id', 'prediction']].merge(truth_pairs[[
            'psm_id', 'dataset', 'phosphate_count', 'truth', 'alternative', 'T', 'O_truth',
            'O_alternative', 'truth_pair_class']], left_on=['psm_id', 'prediction'],
            right_on=['psm_id', 'alternative'], how='left', validate='1:1')
        assert errors['truth_pair_class'].notna().all()
        error_details.append(errors.drop(columns='alternative').assign(method=method))
        counts = evaluated.groupby(COHORT).agg(cohort_psms=('psm_id', 'size'), valid_unique=('valid', 'sum'))
        counts = counts.join(errors.groupby(COHORT + ['truth_pair_class']).size().unstack(fill_value=0))
        categories = ['T0', 'O0', 'truth_only', 'both_sides', 'alternative_only']
        counts = counts.reindex(columns=['cohort_psms', 'valid_unique', *categories], fill_value=0).fillna(0).astype(int)
        counts['wrong_total'] = counts[categories].sum(axis=1)
        counts['not_evaluable_unique'] = counts['cohort_psms'] - counts['valid_unique']
        error_counts.append(counts.reset_index().assign(method=method))
    psm = psm.drop(columns=['verified_truth_sites', *METHODS])
    save(psm, 'psm_classes.tsv.gz')
    save(pairs.drop(columns=['truth', 'observed_pair', 'theoretical_pair']), 'pairwise_T_O.tsv.gz')
    save(truth_pairs[['dataset', 'psm_id', 'isomer_pair_id', 'truth', 'alternative', 'T',
                      'O_truth', 'O_alternative', 'coverage', 'truth_pair_class']],
         'truth_pairwise_T_O.tsv.gz')
    save(pd.concat(error_details, ignore_index=True), 'method_error_psms.tsv.gz')
    for table, filename in [
        (psm.groupby(COHORT + ['psm_class']).size().rename('n').reset_index(), 'psm_counts.tsv'),
        (pairs.groupby(COHORT + ['pair_class']).size().rename('n').reset_index(), 'pairwise_counts.tsv'),
        (psm.groupby(COHORT + ['truth_support_class']).size().rename('n').reset_index(),
         'psm_truth_support_counts.tsv'),
        (pd.concat(error_counts, ignore_index=True), 'method_error_counts.tsv')]:
        save(table, filename)
        print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
