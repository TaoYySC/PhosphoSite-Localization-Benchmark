"""Recover the held-out candidate scores of the archived TP comparison."""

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from pipelines.external_evaluation.validation.plot_accuracy import ARCHIVE, DATA, EXPECTED, METHODS, read_archive

sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE / 'pipelines/external_evaluation/validation'))
from pipelines.external_evaluation.validation.all_native_tpe_accuracy import load_scores
from phosloc.integration_common import CLUSTER, K, KEYS, S


def score_tp(candidates, terms, test_ids):
    # Retain the candidate scores from the archived feature_only_accuracy.fit_and_call.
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
    scored = candidates.loc[test, KEYS + ['native_score']].assign(tp_score=scores, is_true=truth[test])
    assert set(scored[K]) == set(test_ids)
    return scored


def compare_calls(scored, cohort, native):
    native = native.set_index(K, verify_integrity=True).loc[cohort.index]
    for field in ('dataset', 'group', 'true_position', 'candidate_sites', CLUSTER):
        assert native[field].astype(str).equals(cohort[field].astype(str)), field
    assert native.n_phospho.eq(1).all() and native.common_evaluable.all()
    assert native.candidate_set_verified.all() and native.tie_set_complete.all()
    focal = scored[scored[K].isin(cohort.index)].copy()
    assert focal.groupby(K).is_true.sum().eq(1).all()
    legal = cohort.candidate_sites.str.split(';').map(frozenset)
    sites = focal.groupby(K).site.agg(frozenset).loc[cohort.index]
    pd.testing.assert_series_equal(sites, legal, check_names=False)
    original_top = native.top_isoform_sets.str.split('|').map(frozenset)
    assert all(top and top.issubset(allowed) for top, allowed in zip(original_top, legal))
    archived_top_sites = (native.top_isoform_sets.str.split('|').explode()
                          .rename('site').reset_index().assign(original_top=True))
    focal = focal.merge(archived_top_sites, on=KEYS, how='left', validate='one_to_one')
    focal['original_top'] = focal.original_top.eq(True)
    focal['native_score_rank'] = focal.groupby(K).native_score.rank(method='max', ascending=False).astype(int)
    focal['tp_rank'] = focal.groupby(K).tp_score.rank(method='max', ascending=False).astype(int)
    for score, top in (('native_score', 'native_score_top'), ('tp_score', 'tp_top')):
        focal[top] = focal[score].eq(focal.groupby(K)[score].transform('max'))
    # The manifest preserves the native winner within ties in exported numeric scores.
    assert not (focal.original_top & ~focal.native_score_top).any()
    original_top_size = focal.groupby(K).original_top.transform('sum')
    focal['original_rank'] = focal.native_score_rank.where(~focal.original_top, original_top_size).astype(int)
    top_sets = {top: focal[focal[top]].groupby(K).site.agg('|'.join).loc[cohort.index]
                for top in ('original_top', 'native_score_top', 'tp_top')}
    actual_tops = top_sets['original_top'].str.split('|').map(frozenset)
    raw_tops = top_sets['native_score_top'].str.split('|').map(frozenset)
    pd.testing.assert_series_equal(actual_tops, original_top, check_names=False)
    truth_sites = cohort.true_position.astype(str).map(lambda site: frozenset((site,)))
    pd.testing.assert_series_equal(actual_tops.eq(truth_sites), native.correct, check_names=False)
    ranks = focal[focal.is_true].set_index(K, verify_integrity=True).loc[cohort.index]
    paired = cohort[['dataset', 'group', CLUSTER, 'true_position', 'n_candidates']].copy()
    paired['original_top_set'] = top_sets['original_top']
    paired['native_score_top_set'] = top_sets['native_score_top']
    paired['tp_top_set'] = top_sets['tp_top']
    paired['native_top_sets_match'] = raw_tops.eq(actual_tops)
    paired['original_correct'] = native.correct
    paired['native_score_rank'] = ranks.native_score_rank
    paired['original_rank'] = ranks.original_rank
    assert paired.original_rank.eq(1).equals(paired.original_correct)
    paired['tp_rank'] = ranks.tp_rank
    paired['tp_correct'] = paired.tp_rank.eq(1)
    return focal, paired.reset_index()


def verify_against_archive(paired):
    archive = read_archive().query("source == 'TP'").set_index(['dataset', 'group', 'method'])
    paired = paired.assign(rescue=paired.tp_correct & ~paired.original_correct,
                           damage=paired.original_correct & ~paired.tp_correct)
    actual = paired.groupby(['dataset', 'group', 'method']).agg(
        n=(K, 'size'), original_correct=('original_correct', 'sum'),
        tp_correct=('tp_correct', 'sum'), rescue=('rescue', 'sum'), damage=('damage', 'sum'))
    assert actual.index.equals(archive.sort_index().index)
    archive = archive.loc[actual.index]
    expected = pd.DataFrame({'n': archive.n, 'original_correct': (archive.n * archive.original_accuracy).round(),
                             'tp_correct': (archive.n * archive.accuracy).round(),
                             'rescue': archive.rescue, 'damage': archive.damage}).astype(int)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    audit = actual.reset_index().assign(matches_archived_tp=True)
    audit.to_csv(DATA / 'Fig4BC_archived_tp_reproduction.tsv', sep='\t', index=False)


def main():
    definitions = ARCHIVE / 'source_feature_definitions'
    blocks = json.loads((definitions / 'blocks.json').read_text())
    terms = sum((blocks[name] for name in ('T', 'MT', 'P_mass', 'P_intensity', 'MP')), [])
    features = pd.read_parquet(definitions / 'candidate_features.parquet',
                               columns=KEYS + ['dataset', 'fold', 'true_position', CLUSTER] + terms)
    states = pd.read_parquet(ARCHIVE / 'source_condition_interactions/conditions.parquet').query("partition == 'held_out'")
    native = pd.read_parquet(S / 'original.parquet')
    assert set(native.method) == set(METHODS)
    all_pairs, all_candidates = [], []
    for dataset, heldout in states.groupby('dataset', sort=True):
        heldout = heldout.sort_values(K).set_index(K, verify_integrity=True)
        cohort = heldout[heldout.group.isin(['G2', 'G3'])]
        assert cohort.groupby('group').size().to_dict() == {group: EXPECTED[dataset, group] for group in ('G2', 'G3')}
        candidates = features[features.dataset.eq(dataset)]
        assert candidates.groupby(CLUSTER).fold.nunique().eq(1).all()
        assert candidates.groupby(K).fold.nunique().eq(1).all()
        for method, native_method in native[native.dataset.eq(dataset)].groupby('method', sort=True):
            assert set(native_method[K]) == set(candidates[K])
            archived_scores = load_scores(native_method, method)
            frame = candidates.merge(archived_scores, on=KEYS, how='left', validate='one_to_one').sort_values(KEYS)
            scored = score_tp(frame, ['native_score'] + terms, heldout.index)
            focal, paired = compare_calls(scored, cohort, native_method)
            all_pairs.append(paired.assign(method=method))
            all_candidates.append(focal.assign(dataset=dataset, method=method))
            print(f'{dataset} {method} recovered', flush=True)
    paired = pd.concat(all_pairs, ignore_index=True).sort_values(['dataset', 'group', K, 'method'])
    assert not paired.duplicated([K, 'method']).any()
    assert paired.groupby(K).method.nunique().eq(len(METHODS)).all()
    verify_against_archive(paired)
    paired.to_parquet(DATA / 'Fig4BC_paired_calls.parquet', index=False)
    pd.concat(all_candidates, ignore_index=True).to_parquet(DATA / 'Fig4B_candidate_scores.parquet', index=False)
    print(f'{len(paired):,} paired calls verified against all archived G2/G3 × method TP aggregates.', flush=True)


if __name__ == '__main__':
    main()
