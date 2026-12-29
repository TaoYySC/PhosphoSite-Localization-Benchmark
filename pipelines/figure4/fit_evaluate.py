"""Refit T, P and TP for ten methods on the expanded Figure 4 cohort."""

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

import json
import os
import sys
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

W = Path(__file__).resolve().parent
ROOT = DATA
MAIN = ROOT / 'results/manuscript_figures/main'
ARCHIVE = MAIN / 'Figure4_Condition_Dependent_Information_Utilization'
K = 'psm_id'
KEYS = [K, 'site']
METHODS = ('AScorePro', 'Andromeda', 'DeepFLR', 'DeepMS2', 'DeepRescore2',
           'LuciPHOr2', 'PTMProphet', 'PhosSight', 'PhosphoRS', 'Prosit-PTM')
EVAL_NAME = {'Andromeda': 'MaxQuant', 'DeepMS2': 'DeepMS2-phospho'}
PROSIT_RUNS = {
    'PXD000138': ROOT / 'results/PXD000138/paper_localization_v1/full_96_runs',
    'PXD031171': ROOT / 'results/PXD031171/paper_localization_v1/main_3_runs_unfiltered',
}
SCORE_FIELD = {
    'AScorePro': ('raw_score', 'candidate_sites'),
    'Andromeda': ('raw_score', 'candidate_sites'),
    'DeepFLR': ('raw_score', 'candidate_sites'),
    'DeepMS2': ('raw_score', 'candidate_sites'),
    'DeepRescore2': ('score', 'candidate_sites'),
    'LuciPHOr2': ('raw_score', 'candidate_sites'),
    'PTMProphet': ('probability', 'position'),
    'PhosSight': ('score', 'candidate_sites'),
    'PhosphoRS': ('isoform_probability', 'candidate_sites'),
    'Prosit-PTM': ('score', 'candidate_sites'),
}
OUT = W / 'results'


def fit_and_score(candidates, terms):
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
    scored = candidates.loc[test, KEYS].assign(score=scores, is_true=truth[test])
    scored['rank'] = scored.groupby(K).score.rank(method='max', ascending=False).astype(int)
    top = scored.score.eq(scored.groupby(K).score.transform('max'))
    winners = scored[top].groupby(K).agg(top_count=('site', 'size'), true_on_top=('is_true', 'any'))
    correct = winners.top_count.eq(1) & winners.true_on_top
    ranks = scored[scored.is_true].set_index(K)['rank']
    assert ranks.eq(1).equals(correct.reindex(ranks.index))
    return correct, ranks


def phospho_site(modified):
    sequence = str(modified).strip('_.')
    residue, sites, index = 0, [], 0
    while index < len(sequence):
        if sequence.startswith('[UNIMOD:21]', index):
            sites.append(residue)
            index += len('[UNIMOD:21]')
        elif sequence[index] == '[':
            index = sequence.find(']', index) + 1
        else:
            if sequence[index].isalpha() and sequence[index].isupper():
                residue += 1
            index += 1
    return sites


def run_key(value):
    name = str(value)
    name = name[:-4] if name.endswith('.raw') else name
    return name[4:] if name.startswith('run_') else name


def load_prosit_scores(cohort):
    rows = []
    for dataset, local in cohort.groupby('dataset'):
        base = PROSIT_RUNS[dataset]
        evaluation = pd.read_csv(base / 'evaluation/fixed_cohort_localization.tsv', sep='\t')
        if 'scan_number' in evaluation.columns:
            evaluation = evaluation.rename(columns={'scan_number': 'native_scan', 'sequence': 'peptide_sequence'})
        local = local.merge(evaluation[['psm_id', 'raw_file', 'native_scan']], on='psm_id', validate='1:1')
        isoforms = pd.read_csv(
            base / 'output/results/percolator/localize_scores/rescore.percolator.psms.txt', sep='\t',
            usecols=['PSMId', 'filename', 'score', 'peptide'])
        isoforms['run_key'] = isoforms.filename.map(run_key)
        isoforms['scan'] = isoforms.PSMId.str.extract(r'^run_[^-]+-(\d+)-', expand=False).astype(int)
        isoforms['sites'] = isoforms.peptide.map(phospho_site)
        isoforms = isoforms[isoforms.sites.map(len).eq(1)].copy()
        isoforms['site'] = isoforms.sites.map(lambda sites: str(sites[0]))
        isoforms['sequence'] = isoforms.peptide.map(lambda peptide: __import__('re').sub(r'\[.*?\]', '', str(peptide).strip('_.')))
        local = local.assign(run_key=local.raw_file.map(run_key), scan=local.native_scan.astype(int))
        merged = local.merge(isoforms, on=['run_key', 'scan'], how='left')
        merged = merged[merged.sequence.eq(merged.peptide_sequence)]
        for psm, group in merged.groupby('psm_id'):
            needed = set(str(group.candidate_sites.iloc[0]).split(';'))
            chosen = group[group.site.isin(needed)].sort_values('score', ascending=False).drop_duplicates('site')
            assert set(chosen.site) == needed, psm
            rows.append(chosen[[K, 'site']].assign(native_score=chosen.score.to_numpy()))
    scores = pd.concat(rows, ignore_index=True)
    assert not scores.duplicated(KEYS).any()
    return scores


def load_method_scores(evaluation, cohort, method):
    if method == 'Prosit-PTM':
        return load_prosit_scores(cohort)
    field, site = SCORE_FIELD[method]
    records = evaluation[evaluation.method.eq(EVAL_NAME.get(method, method))].copy()
    expected = cohort.set_index(K).spectrum_id
    assert records.set_index(K).spectrum_id.eq(expected.reindex(records[K]).to_numpy()).all()
    chunks = []
    for source, group in records.groupby('native_prediction_source'):
        path = Path(source) / 'candidate_scores.tsv'
        columns = pd.read_csv(path, sep='\t', nrows=0).columns
        key = K if K in columns else 'spectrum_id'
        table = pd.read_csv(path, sep='\t', usecols=[key, site, field], dtype={site: str})
        table = table[table[key].isin(set(group[key]))].rename(columns={site: 'site', field: 'native_score'})
        if key != K:
            table = table.merge(group[[key, K]].drop_duplicates(), on=key, validate='many_to_one')
        chunks.append(table[KEYS + ['native_score']])
    scores = pd.concat(chunks, ignore_index=True).drop_duplicates()
    assert not scores.duplicated(KEYS).any(), method
    scores['site'] = scores.site.astype(str)
    return scores


def original_calls(scores, cohort, tops):
    frame = scores.merge(cohort[[K, 'true_position', 'candidate_sites']], on=K, validate='many_to_one')
    frame['native_rank'] = frame.groupby(K).native_score.rank(method='max', ascending=False).astype(int)
    numeric_top = frame.native_score.eq(frame.groupby(K).native_score.transform('max'))
    manifest = tops.str.split('|').map(frozenset)
    legal = cohort.set_index(K).candidate_sites.str.split(';').map(frozenset)
    assert all(top and top <= legal.loc[pid] for pid, top in manifest.items())
    frame = frame.merge(manifest.rename('manifest_top'), left_on=K, right_index=True)
    frame['original_top'] = [site in top for site, top in zip(frame.site, frame.manifest_top)]
    assert frame.groupby(K).original_top.sum().eq(manifest.map(len)).all()
    top_size = frame.groupby(K).original_top.transform('sum')
    frame['original_rank'] = frame.native_rank.where(~frame.original_top, top_size).astype(int)
    truth = frame[frame.site.eq(frame.true_position.astype(str))].set_index(K)
    correct = manifest.map(len).eq(1) & manifest.map(lambda top: next(iter(top))).eq(
        cohort.set_index(K).true_position.astype(str))
    assert truth.original_rank.eq(1).equals(correct.reindex(truth.index))
    numeric = frame[numeric_top].groupby(K).site.agg(frozenset)
    disagree = int((numeric != manifest.reindex(numeric.index)).sum())
    return correct, truth.original_rank, disagree


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = json.loads((ARCHIVE / 'source_feature_definitions/blocks.json').read_text())
    strategies = {
        'T': blocks['T'] + blocks['MT'],
        'P': blocks['P_mass'] + blocks['P_intensity'] + blocks['MP'],
    }
    strategies['TP'] = strategies['T'] + strategies['P']
    terms = strategies['TP']
    cohort = pd.read_parquet(W / 'inputs/cohort.parquet')
    archived = pd.read_parquet(
        ARCHIVE / 'source_feature_definitions/candidate_features.parquet',
        columns=KEYS + ['dataset', 'fold', 'true_position', 'leakage_cluster', 'group', 'partition'] + terms)
    previous = pd.read_parquet(ROOT / 'Figure4_Prosit_Workspace/inputs/added_candidate_features.parquet')
    added = pd.read_parquet(W / 'inputs/added_candidate_features.parquet')
    needed = list(archived.columns)
    for name, frame in (('previous', previous), ('added', added)):
        missing = [column for column in needed if column not in frame.columns]
        if missing:
            raise RuntimeError(f"{name} features missing columns: {missing}")
    features = pd.concat([archived, previous[needed], added[needed]], ignore_index=True)
    features = features[features.psm_id.isin(set(cohort.psm_id))].copy()
    features['site'] = features.site.astype(str)
    features['true_position'] = features.true_position.astype(str)
    check = features[[K, 'fold']].drop_duplicates().merge(cohort[[K, 'fold']], on=K, suffixes=('_feat', '_cohort'))
    assert check.fold_feat.eq(check.fold_cohort).all()
    assert features.psm_id.nunique() == len(cohort)

    evaluation = pd.read_parquet(
        MAIN / 'Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm/plot_data/psm_evaluation_with_prosit_ptm.parquet',
        columns=['dataset', K, 'method', 'spectrum_id', 'native_prediction_source', 'top_isoform_sets',
                 'common_evaluable', 'candidate_set_verified'])
    evaluation = evaluation[evaluation.dataset.isin(['PXD000138', 'PXD031171']) & evaluation[K].isin(set(cohort[K]))]
    archived_original = pd.read_parquet(
        MAIN / 'Figure4_Targeted_Diagnostic_Information_Utilization/input_manifest/original.parquet',
        columns=['dataset', K, 'method', 'correct', 'top_isoform_sets'])

    accuracy_rows, paired_rows, audits = [], [], []
    held = cohort[cohort.partition.eq('held_out') & cohort.group.isin(['G2', 'G3'])].copy()
    for dataset, local in cohort.groupby('dataset', sort=True):
        candidates = features[features.dataset.eq(dataset)].copy()
        local_eval = evaluation[evaluation.dataset.eq(dataset)]
        held_ids = held[held.dataset.eq(dataset)].set_index(K)
        for method in METHODS:
            scores = load_method_scores(local_eval, local, method)
            frame = candidates.merge(scores, on=KEYS, how='left', validate='one_to_one').sort_values(KEYS)
            assert np.isfinite(frame.native_score).all(), (dataset, method, int(frame.native_score.isna().sum()))
            assert len(frame) == len(candidates)
            tops = local_eval[local_eval.method.eq(EVAL_NAME.get(method, method))].set_index(K).top_isoform_sets.astype(str)
            assert set(tops.index) == set(local[K])
            original_correct, original_rank, disagree = original_calls(scores, local, tops)
            if method != 'Prosit-PTM':
                old = archived_original[archived_original.dataset.eq(dataset) & archived_original.method.eq(method)]
                overlap = old.set_index(K)
                shared = overlap.index.intersection(original_correct.index)
                assert original_correct.reindex(shared).eq(overlap.correct.reindex(shared)).all(), (dataset, method)
                assert tops.reindex(shared).eq(overlap.top_isoform_sets.astype(str).reindex(shared)).all()
            enhanced = {}
            for source, cols in strategies.items():
                enhanced[source] = fit_and_score(frame, ['native_score'] + cols)
            for group, mask in held_ids.groupby('group'):
                ids = mask.index
                baseline = original_correct.loc[ids]
                info = dict(dataset=dataset, method=method, group=group, n=len(ids),
                            original_accuracy=float(baseline.mean()))
                for source, (correct, ranks) in enhanced.items():
                    values = correct.loc[ids]
                    accuracy_rows.append(dict(
                        **info, source=source, accuracy=float(values.mean()),
                        gain=float(values.mean() - baseline.mean()),
                        rescue=int((values & ~baseline).sum()),
                        damage=int((~values & baseline).sum())))
                tp_correct, tp_rank = enhanced['TP']
                paired_rows.append(pd.DataFrame({
                    K: ids, 'dataset': dataset, 'group': group, 'method': method,
                    'leakage_cluster': mask.leakage_cluster.to_numpy(),
                    'n_candidates': mask.candidate_sites.str.split(';').str.len().to_numpy(),
                    'original_correct': baseline.to_numpy(),
                    'original_rank': original_rank.loc[ids].to_numpy(),
                    'tp_correct': tp_correct.loc[ids].to_numpy(),
                    'tp_rank': tp_rank.loc[ids].to_numpy(),
                }))
            audits.append(dict(dataset=dataset, method=method, native_top_disagreements=disagree,
                               psms=len(local), candidates=len(frame)))
            print(dataset, method, 'evaluated', flush=True)

    accuracy = pd.DataFrame(accuracy_rows)
    paired = pd.concat(paired_rows, ignore_index=True)
    assert paired.groupby([K, 'dataset']).method.nunique().eq(len(METHODS)).all()
    accuracy.to_csv(OUT / 'paired_accuracy.tsv', sep='\t', index=False)
    paired.to_parquet(OUT / 'paired_calls.parquet', index=False)
    pd.DataFrame(audits).to_csv(OUT / 'native_score_audit.tsv', sep='\t', index=False)

    best = []
    for (dataset, group), rows in accuracy.groupby(['dataset', 'group'], sort=True):
        original = rows[['method', 'original_accuracy']].drop_duplicates()
        first = original.sort_values(['original_accuracy', 'method'], ascending=[False, True]).iloc[0]
        last = rows.sort_values(['accuracy', 'method', 'source'], ascending=[False, True, True]).iloc[0]
        best.append(dict(dataset=dataset, group=group, n=int(rows.n.iloc[0]),
                         original_method=first.method, original_accuracy=first.original_accuracy,
                         enhanced_method=last.method, enhanced_source=last.source,
                         enhanced_accuracy=last.accuracy,
                         difference_pp=100 * (last.accuracy - first.original_accuracy)))
    pd.DataFrame(best).to_csv(OUT / 'best_accuracy.tsv', sep='\t', index=False)

    distributions = []
    medians = []
    for (dataset, group), frame in paired.groupby(['dataset', 'group'], sort=True):
        meta = frame[[K, 'leakage_cluster', 'n_candidates']].drop_duplicates().set_index(K).sort_index()
        before = frame.pivot(index=K, columns='method', values='original_rank').loc[meta.index, list(METHODS)]
        after = frame.pivot(index=K, columns='method', values='tp_rank').loc[meta.index, list(METHODS)]
        original_count = frame.groupby(K).original_correct.sum().loc[meta.index]
        tp_count = frame.groupby(K).tp_correct.sum().loc[meta.index]
        n = len(meta)
        for condition, values in (('Original', original_count), ('TP', tp_count)):
            counts = np.bincount(values.to_numpy(int), minlength=len(METHODS) + 1)
            distributions.extend(dict(dataset=dataset, group=group, condition=condition, correct_tools=k,
                                      psms=int(count), total_psms=n, percent=100 * count / n)
                                 for k, count in enumerate(counts))
        median_before = np.median(before.to_numpy(float), axis=1)
        median_after = np.median(after.to_numpy(float), axis=1)
        medians.append(meta.reset_index().assign(
            dataset=dataset, group=group, original_rank=median_before, tp_rank=median_after,
            rank_improvement=median_before - median_after))
    pd.DataFrame(distributions).to_csv(OUT / 'correct_method_distributions.tsv', sep='\t', index=False)
    median = pd.concat(medians, ignore_index=True)
    median.to_csv(OUT / 'per_psm_median_ranks.tsv', sep='\t', index=False)
    eligible = median[median.original_rank.gt(1)].copy()
    improved = eligible.tp_rank.lt(eligible.original_rank)
    eligible['outcome'] = np.select(
        [eligible.tp_rank.eq(1), improved & eligible.tp_rank.gt(1),
         eligible.tp_rank.eq(eligible.original_rank), eligible.tp_rank.gt(eligible.original_rank)],
        ['Fully rescued', 'Partially improved', 'Unchanged', 'Worsened'], default='Invalid')
    assert eligible.outcome.ne('Invalid').all()
    transitions = (eligible.groupby(['dataset', 'group', 'original_rank', 'tp_rank', 'outcome'])
                   .size().rename('count').reset_index())
    transitions.to_csv(OUT / 'rank_transition_counts.tsv', sep='\t', index=False)
    summary = {
        'heldout_g2_g3': {f'{dataset}|{group}': int(count)
                         for (dataset, group), count in held.groupby(['dataset', 'group']).size().items()},
        'half_median_ranks': int(((median.original_rank % 1) != 0).sum() + ((median.tp_rank % 1) != 0).sum()),
        'gain_min': float(accuracy.gain.min()),
        'gain_max': float(accuracy.gain.max()),
        'best': best,
    }
    (OUT / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
