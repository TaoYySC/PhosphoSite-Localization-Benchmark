"""Evaluate three Figure 4 feature blocks on peptide-family-held-out PSMs."""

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

import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / 'pipelines/external_evaluation/validation'))
from pipelines.external_evaluation.validation.freeze_external_model import ARCHIVE, DEV, FIG1, K, METHODS, OUT, center, fit, load_scores, np, outcomes, pd
from sklearn.model_selection import GroupKFold

spec = importlib.util.spec_from_file_location('figure5_evaluate', Path(__file__).resolve().parent / 'evaluate_external_datasets.py')
original_evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original_evaluation)

STRATEGIES = ('T', 'P', 'TP')
ALIASES = {'Andromeda': 'MaxQuant', 'DeepMS2': 'DeepMS2-phospho'}


def export(frame, name):
    frame.to_csv(DEST / f'{name}.tsv', sep='\t', index=False, na_rep='NA')


def add_states(frame):
    truth_in_top = [str(truth) in top.split('|') for truth, top in zip(frame.truth_sites, frame.Original_top_set)]
    frame['original_state'] = np.select(
        [frame.Original_correct, frame.Original_unique, truth_in_top],
        ['Correct unique', 'Wrong unique', 'Top tie includes truth'], default='Top tie excludes truth')
    frame['enhanced_state'] = np.select(
        [frame.Enhanced_correct, frame.Enhanced_unique], ['Correct unique', 'Wrong unique'], default='Top tie')
    return frame


def main():
    definitions = json.loads((ARCHIVE / 'source_feature_definitions/blocks.json').read_text())
    t = definitions['T'] + definitions['MT']
    p = definitions['P_mass'] + definitions['P_intensity'] + definitions['MP']
    strategies = {'T': t, 'P': p, 'TP': t + p}
    features = pd.read_parquet(OUT / 'external_T_features.parquet').merge(
        pd.read_parquet(DEST / 'external_P_features.parquet'), on=[K, 'site'], validate='one_to_one')
    meta = pd.read_parquet(FIG1 / 'plot_data/input_psms.parquet').query('dataset not in @DEV').set_index(K)
    eligibility = pd.read_table(OUT / 'external_psm_eligibility.tsv').set_index(K)
    meta = meta.join(eligibility[['valid_truth', 'theoretical_features', 'family']])
    legal = meta.candidate_sites.map(lambda value: frozenset(str(value).split(';')))
    actual = features.groupby(K).site.agg(frozenset)
    assert actual.eq(legal.reindex(actual.index)).all() and np.isfinite(features[t+p].to_numpy(float)).all()
    native_all = pd.read_parquet(FIG1 / 'plot_data/psm_evaluation.parquet').query('dataset not in @DEV')
    candidates = set(actual.index) & set(meta.index[meta.valid_truth & meta.theoretical_features])
    scores, coverage = {}, []
    for method in METHODS:
        name = ALIASES.get(method, method)
        native = native_all[native_all.method.eq(name) & native_all[K].isin(candidates)]
        native = native.loc[native.prediction_valid & native.method_evaluable & native.truth_verified &
                            native.candidate_set_verified & native.tie_set_complete]
        numeric = load_scores(native, method)
        exact = numeric.groupby(K).site.agg(frozenset)
        finite = numeric.assign(valid=np.isfinite(numeric.native_score)).groupby(K).valid.all()
        compatible = exact.index[exact.eq(legal.reindex(exact.index)) & finite.reindex(exact.index)]
        candidates &= set(compatible)
        scores[method] = (native.set_index(K, verify_integrity=True), numeric)
    for ds, group in meta.groupby('dataset', sort=False):
        available = group.index.isin(candidates)
        families = group.loc[available, 'family'].nunique()
        coverage.append(dict(dataset=ds, inputs=len(group), t_features=int(group.theoretical_features.sum()),
                             p_complete=int(group.index.isin(actual.index).sum()), common_psms=int(available.sum()),
                             families=families, folds=min(5, families) if families >= 2 else 0))
    coverage = pd.DataFrame(coverage)
    cv_meta = meta.loc[meta.index.isin(candidates), ['dataset','family','truth_sites']].copy()
    cv_meta['fold'] = -1
    for ds, group in cv_meta.groupby('dataset'):
        group = group.sort_index()
        n = min(5, group.family.nunique())
        if n < 2:
            continue
        for fold, (train, test) in enumerate(GroupKFold(n).split(group, groups=group.family)):
            assert set(group.family.iloc[train]).isdisjoint(group.family.iloc[test])
            cv_meta.loc[group.index[test], 'fold'] = fold
    cv_meta = cv_meta[cv_meta.fold.ge(0)]
    coverage['evaluated_psms'] = coverage.dataset.map(cv_meta.dataset.value_counts()).fillna(0).astype(int)
    export(coverage, 'dataset_evaluation_coverage')
    export(cv_meta.reset_index(), 'psm_folds')
    base = features.merge(cv_meta.reset_index().rename(columns={'truth_sites':'true_position'}),
                          on=[K,'dataset'], validate='many_to_one')
    rows, coefficients, pooled = [], [], []
    for method, (native, numeric) in scores.items():
        frame = base.merge(numeric, on=[K,'site'], validate='one_to_one').sort_values([K,'site']).reset_index(drop=True)
        assert len(frame) == len(base)
        original = outcomes(frame, frame.native_score, native.top_isoform_sets)
        expected = (native.is_correct & native.tie_count.eq(1)).reindex(original.index)
        assert original.correct.eq(expected).all()
        for strategy, terms in strategies.items():
            terms = ['native_score', *terms]
            x = center(frame, terms)
            truth = frame.site.eq(frame.true_position.astype(str)).to_numpy()
            predictions = np.full(len(frame), np.nan)
            for dataset, group in frame.groupby('dataset'):
                for fold, test in group.groupby('fold'):
                    learn = frame.dataset.eq(dataset) & frame.fold.ne(fold)
                    weights = fit(x, truth, learn.to_numpy())
                    predictions[test.index] = (x[test.index] @ weights).round(12)
                    coefficients.extend(dict(method=method, strategy=strategy, dataset=dataset, fold=fold,
                                             feature=term, weight=weight) for term, weight in zip(terms, weights))
            assert np.isfinite(predictions).all()
            enhanced = outcomes(frame, predictions)
            result = cv_meta.join(original.add_prefix('Original_')).join(enhanced.add_prefix('Enhanced_'))
            result = add_states(result).assign(method=method, strategy=strategy)
            pooled.append(result.reset_index())
            for label, part in list(result.groupby('dataset')) + [('Macro average', result), ('Micro average', result)]:
                receipt = original_evaluation.summary(part, label, macro=(label == 'Macro average'))
                by_dataset = part.groupby('dataset')[['Original_correct','Enhanced_correct']].sum()
                rows.append(dict(method=method, strategy=strategy, **receipt,
                                 datasets_evaluated=len(by_dataset),
                                 datasets_improved=int((by_dataset.Enhanced_correct > by_dataset.Original_correct).sum())))
        print(method, len(original), flush=True)
    results = pd.DataFrame(rows)
    detail = pd.concat(pooled, ignore_index=True)
    transitions = (detail.groupby(['method','strategy','dataset','original_state','enhanced_state'])
                   .size().rename('n').reset_index())
    assert detail.groupby(['method','strategy'])[K].nunique().eq(len(cv_meta)).all()
    np.testing.assert_allclose(results.query("dataset != 'Macro average'").delta_pp,
                              (results.query("dataset != 'Macro average'").rescues - results.query("dataset != 'Macro average'").losses)
                              / results.query("dataset != 'Macro average'").paired_n * 100)
    export(results, 'paired_accuracy')
    export(transitions, 'rescue_damage_transitions')
    export(pd.DataFrame(coefficients), 'fold_coefficients')
    detail.to_parquet(DEST / 'paired_psm_outcomes.parquet', index=False)


if __name__ == '__main__':
    main()
