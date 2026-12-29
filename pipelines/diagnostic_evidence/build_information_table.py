"""Join the candidate-pair T/O ledger to native localization exports."""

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

import numpy as np
import pandas as pd

from pipelines.diagnostic_evidence.classify_disagreement import METHODS, OUTPUT, PREDICTIONS, position_set


def read_predictions(dataset):
    def read(path):
        frame = pd.read_csv(PREDICTIONS / path, dtype=str, keep_default_na=False)
        return frame.set_index('psm_id', verify_integrity=True)

    predictions = read(f'{dataset}_psm_predictions.csv')
    status = read(f'metadata/{dataset}_prediction_status.csv')
    evaluable = read(f'metadata/{dataset}_method_evaluable.csv')
    assert set(predictions.index) == set(status.index) == set(evaluable.index)
    return predictions, status, evaluable


def main():
    ledger = pd.read_csv(OUTPUT / 'pairwise_T_O.tsv.gz', sep='\t', dtype={
        'positions_a': str, 'positions_b': str})
    ledger = ledger.rename(columns={'dataset': 'Dataset', 'psm_id': 'PSM_ID',
        'isomer_pair_id': 'Candidate_pair_ID', 'phosphate_count': 'Phosphate_count',
        'positions_a': 'Candidate_A', 'positions_b': 'Candidate_B',
        'T': 'Theoretical_SDI_count', 'O': 'Observed_SDI_count', 'O_a': 'Observed_SDI_A',
        'O_b': 'Observed_SDI_B', 'coverage': 'Observed_SDI_coverage', 'pair_class': 'TO_class'})
    key = ['Dataset', 'PSM_ID', 'Candidate_pair_ID']
    assert not ledger.duplicated(key).any()
    assert ledger['Observed_SDI_count'].le(ledger['Theoretical_SDI_count']).all()
    ledger['Candidate_pair'] = ledger['Candidate_A'] + ' vs ' + ledger['Candidate_B']
    results = []
    for dataset, pairs in ledger.groupby('Dataset', sort=False):
        predictions, status, evaluable = read_predictions(dataset)
        assert pairs['PSM_ID'].isin(predictions.index).all()
        truth = predictions['verified_truth_sites'].map(position_set)
        pairs = pairs.copy()
        pairs['Ground_truth'] = pairs['PSM_ID'].map(truth)
        truth_on_a = pairs['Candidate_A'].eq(pairs['Ground_truth'])
        truth_on_b = pairs['Candidate_B'].eq(pairs['Ground_truth'])
        pairs['Pair_contains_truth'] = truth_on_a | truth_on_b
        for method in METHODS:
            block = pairs.copy()
            block['Method'] = method
            raw = block['PSM_ID'].map(predictions[method])
            block['Original_localization'] = raw.where(~raw.isin(['', 'NA'])).astype('string')
            block['Prediction_status'] = block['PSM_ID'].map(status[method])
            evaluable_unique = (block['PSM_ID'].map(evaluable[method]).str.lower().eq('true')
                                & raw.str.fullmatch(r'\d+(;\d+)*'))
            chosen = raw.where(evaluable_unique).map(position_set, na_action='ignore')
            block['Localization_correct'] = chosen.eq(block['Ground_truth']).astype('boolean').where(evaluable_unique)
            wrong = evaluable_unique & ~block['Localization_correct'].fillna(False)
            wrong_pair = wrong & ((truth_on_a & chosen.eq(block['Candidate_B'])) |
                                  (truth_on_b & chosen.eq(block['Candidate_A'])))
            block['Is_error_pair'] = wrong_pair
            block['Observed_SDI_truth'] = (block['Observed_SDI_A'].where(truth_on_a, block['Observed_SDI_B'])
                                           .astype('Int64').where(block['Pair_contains_truth']))
            block['Observed_SDI_competitor'] = block['Observed_SDI_count'] - block['Observed_SDI_truth']
            block['Unassigned_SDI_count'] = pd.Series(pd.NA, index=block.index, dtype='Int64')
            block['Utilized_SDI_count'] = pd.Series(pd.NA, index=block.index, dtype='Int64')
            block['Information_utilization'] = pd.Series(pd.NA, index=block.index, dtype='Float64')
            block['Utilization_evidence_status'] = 'no_verified_pairwise_trace'
            block['Information_class'] = np.select([
                wrong_pair & block['Observed_SDI_count'].eq(0), wrong_pair],
                ['Information-limited', 'Indeterminate'], default='Not_applicable')
            block['Classification_reason'] = np.select([
                wrong_pair & block['Theoretical_SDI_count'].eq(0),
                wrong_pair & block['Observed_SDI_count'].eq(0), wrong_pair,
                ~evaluable_unique, wrong],
                ['T0', 'T_positive_O0', 'O_positive_U_unverified', 'no_evaluable_unique_prediction',
                 'other_candidate_pair'], default='correct_localization')
            results.append(block)
    full = pd.concat(results, ignore_index=True)
    assert len(full) == len(ledger) * len(METHODS)
    errors = full.loc[full['Is_error_pair']].copy()
    assert not errors.duplicated(['Dataset', 'PSM_ID', 'Method']).any()
    reference = pd.read_csv(OUTPUT / 'method_error_counts.tsv', sep='\t').set_index(['dataset', 'method'])
    summary = errors.groupby(['Dataset', 'Method']).agg(
        Wrong_top1=('Is_error_pair', 'size'), Information_limited=('Information_class', lambda x: x.eq('Information-limited').sum()),
        Indeterminate=('Information_class', lambda x: x.eq('Indeterminate').sum()))
    truth_only = errors['Observed_SDI_truth'].gt(0) & errors['Observed_SDI_competitor'].eq(0)
    summary['Truth_side_only'] = errors.loc[truth_only].groupby(['Dataset', 'Method']).size().reindex(summary.index, fill_value=0)
    for derived, expected in [('Wrong_top1', reference['wrong_total']),
                              ('Information_limited', reference['T0'] + reference['O0']),
                              ('Truth_side_only', reference['truth_only'])]:
        assert summary[derived].eq(expected.reindex(summary.index)).all()
    summary['Information_recoverable_confirmed'] = 0
    summary['Information_limited_fraction'] = summary['Information_limited'] / summary['Wrong_top1']
    full.to_parquet(OUTPUT / 'psm_candidate_pair_method_information.parquet', compression='zstd', index=False)
    errors.to_csv(OUTPUT / 'figure2_error_pairs.tsv.gz', sep='\t', index=False, na_rep='NA')
    summary.to_csv(OUTPUT / 'figure2_information_class_counts.tsv', sep='\t')
    print(full.groupby('Dataset').size().to_string())
    print(summary.groupby('Dataset').sum(numeric_only=True).drop(columns='Information_limited_fraction').to_string())


if __name__ == '__main__':
    main()
