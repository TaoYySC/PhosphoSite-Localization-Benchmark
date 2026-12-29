"""Cross-fitted, method-blind directional evidence screen for actual error pairs."""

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

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

OUT = DATA / "results/pairwise_diagnostic_information_v1/figure2_def/reliable_direction"
FIGURE = OUT.parent
BASE = FIGURE.parent
RESULTS = BASE.parent
MATCHES = RESULTS / 'shared_failure_analysis/04_spectral_evidence/full/experimental_sdi_matches.tsv.gz'
PAIR = ['psm_id', 'isomer_pair_id']
FAMILIES = {
    'PXD000138': ('formal/unified_search/benchmark/split_manifest.tsv', 'synthetic_family_component'),
    'PXD031171': ('formal/splits/split_manifest.tsv', 'component_id'),
}
TARGET_ACCURACY = .95
MARGIN_GRID = [0., .25, .5, 1., 2., 4., 8., 16.]


def main():
    pairs = pd.read_parquet(FIGURE / 'D3_directional_pairs.parquet')
    accepted = pd.read_parquet(FIGURE / 'D1_D2_observed_peaks.parquet')
    peaks = accepted.loc[accepted['mass_error_ppm'].abs().le(10) & accepted['peak_percent_TIC'].ge(.1),
                         PAIR + ['experimental_peak_index', 'side', 'peak_percent_TIC']]
    cleavage = pd.read_csv(MATCHES, sep='\t', usecols=PAIR + [
        'experimental_peak_index', 'cleavage_position', 'ambiguity_status'])
    cleavage = cleavage.loc[cleavage['ambiguity_status'].eq('unique')].drop(columns='ambiguity_status')
    peaks = peaks.merge(cleavage, on=PAIR + ['experimental_peak_index'], validate='1:1')
    assert len(peaks) == len(accepted.loc[accepted['mass_error_ppm'].abs().le(10) & accepted['peak_percent_TIC'].ge(.1)])
    # A cleavage contributes at most one peak per side, regardless of charge or ion series.
    top = peaks.groupby(PAIR + ['side', 'cleavage_position'])['peak_percent_TIC'].max().reset_index()
    quality = top.groupby(PAIR + ['side'])['peak_percent_TIC'].agg(['size', 'sum']).unstack(fill_value=0)
    quality.columns = [f'{side.lower()}_{measure}' for measure, side in quality.columns]
    pairs = pairs.join(quality, on=PAIR)
    for column in quality.columns:
        pairs[column] = pairs[column].fillna(0)
    pairs['winner_true'] = pairs['true_sum'].gt(pairs['alternative_sum'])
    pairs['winner_intensity'] = pairs[['true_sum', 'alternative_sum']].max(axis=1)
    pairs['loser_intensity'] = pairs[['true_sum', 'alternative_sum']].min(axis=1)
    pairs['winner_cleavages'] = np.where(pairs['winner_true'], pairs['true_size'], pairs['alternative_size'])
    pairs['margin_TIC'] = pairs['winner_intensity'] - pairs['loser_intensity']
    pairs['passes_quality_and_direction'] = (pairs['winner_cleavages'].ge(2) & pairs['margin_TIC'].gt(0)
                                             & pairs['winner_intensity'].ge(2 * pairs['loser_intensity']))
    summaries = []
    evaluated = []
    for dataset, group in pairs.groupby('dataset'):
        path, family_column = FAMILIES[dataset]
        family = pd.read_csv(RESULTS / dataset / path, sep='\t', usecols=['psm_id', family_column], dtype=str).drop_duplicates()
        family = family.loc[family['psm_id'].isin(group['psm_id'])]
        group = group.merge(family, on='psm_id', how='left', validate='m:1')
        assert group[family_column].notna().all()
        group['fold'] = group[family_column].map(lambda x: int(sha256(f'fig2direction|{x}'.encode()).hexdigest(), 16) % 5)
        for fold in range(5):
            training = group.loc[group['fold'].ne(fold) & group['passes_quality_and_direction']]
            test = group.loc[group['fold'].eq(fold)].copy()
            eligible = []
            for threshold in MARGIN_GRID:
                subset = training.loc[training['margin_TIC'].ge(threshold)]
                if len(subset) and subset['winner_true'].mean() >= TARGET_ACCURACY:
                    eligible.append((threshold, len(subset), subset['winner_true'].mean()))
            threshold, train_n, train_accuracy = eligible[0] if eligible else (np.inf, 0, np.nan)
            test['margin_threshold'] = threshold
            test['confident_vote'] = test['passes_quality_and_direction'] & test['margin_TIC'].ge(threshold)
            selected = test.loc[test['confident_vote']]
            summaries.append((dataset, fold, threshold, train_n, train_accuracy, len(selected), int(selected['winner_true'].sum())))
            evaluated.append(test)
    validation = pd.DataFrame(summaries, columns=['dataset', 'fold', 'min_margin_TIC', 'train_selected', 'train_accuracy', 'test_selected', 'test_correct'])
    validation['test_accuracy'] = validation['test_correct'] / validation['test_selected']
    validation.to_csv(OUT / 'family_heldout_validation.tsv', sep='\t', index=False)
    scored = pd.concat(evaluated, ignore_index=True)
    scored[['dataset', *PAIR, 'fold', 'winner_true', 'winner_intensity', 'loser_intensity',
            'margin_TIC', 'passes_quality_and_direction', 'confident_vote']].to_parquet(
                OUT / 'heldout_candidate_pairs.parquet', index=False, compression='zstd')
    errors = pd.read_csv(BASE / 'figure2_error_pairs.tsv.gz', sep='\t', usecols=[
        'Dataset', 'PSM_ID', 'Candidate_pair_ID', 'Ground_truth', 'Original_localization', 'Method', 'Observed_SDI_count'],
        dtype={'Ground_truth': str, 'Original_localization': str})
    errors = errors.loc[errors['Observed_SDI_count'].gt(0)].rename(columns={
        'Dataset': 'dataset', 'PSM_ID': 'psm_id', 'Candidate_pair_ID': 'isomer_pair_id'})
    errors = errors.merge(scored, on=['dataset', *PAIR], validate='m:1', how='left')
    assert errors['Ground_truth'].eq(errors['truth']).all()
    assert errors['Original_localization'].eq(errors['alternative']).all()
    assert errors['Observed_SDI_count'].eq(errors['O_truth'] + errors['O_alternative']).all()
    errors['raw_truth_intensity_higher'] = errors['truth_percent_TIC'].gt(errors['alternative_percent_TIC'])
    errors['passes_truth_screen'] = errors['confident_vote'] & errors['winner_true']
    errors.to_csv(OUT / 'error_pairs_scored.tsv.gz', sep='\t', index=False)
    for grouping, file in [(['dataset'], 'dataset_counts.tsv'), (['dataset','Method'], 'method_counts.tsv')]:
        counts = errors.groupby(grouping).agg(observed_errors=('psm_id', 'size'),
            raw_truth_intensity_higher=('raw_truth_intensity_higher', 'sum'),
            passes_truth_screen=('passes_truth_screen', 'sum'))
        hits = errors.loc[errors['passes_truth_screen']]
        counts['unique_psms_passing'] = hits.groupby(grouping)['psm_id'].nunique()
        counts['unique_psm_pairs_passing'] = hits.drop_duplicates([*PAIR, *grouping]).groupby(grouping).size()
        counts['percent_passing'] = 100 * counts['passes_truth_screen'] / counts['observed_errors']
        counts.to_csv(OUT / file, sep='\t')
        print(counts.to_string())
    print(validation.to_string(index=False))
    print(validation.groupby('dataset')[['test_selected', 'test_correct']].sum())


if __name__ == '__main__':
    main()
