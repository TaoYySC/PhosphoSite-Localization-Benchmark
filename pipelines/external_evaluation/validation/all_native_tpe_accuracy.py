"""Evaluate TPE augmentation separately for each native localization method."""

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
from pathlib import Path

from pipelines.external_evaluation.validation.feature_only_accuracy import fit_and_call, np, pd, plt
from phosloc.integration_common import CLUSTER, K, KEYS, ROOT, S, read, save
from pipelines.external_evaluation.validation.bootstrap_external_effects import Boot

SCORE_FIELD = {
    'AScorePro': 'raw_score', 'Andromeda': 'raw_score', 'DeepFLR': 'raw_score',
    'DeepMS2': 'raw_score', 'DeepRescore2': 'score', 'LuciPHOr2': 'raw_score',
    'PTMProphet': 'probability', 'PhosSight': 'score', 'PhosphoRS': 'isoform_probability',
}
DEST = 'publication_checks/all_native_tpe'


def load_scores(native, method):
    chunks = []
    score_field = SCORE_FIELD[method]
    site = 'position' if method == 'PTMProphet' else 'candidate_sites'
    for source, records in native.groupby('native_prediction_source'):
        path = Path(source) / 'candidate_scores.tsv'
        fields = pd.read_csv(path, sep='\t', nrows=0).columns
        key = K if K in fields else 'spectrum_id'
        table = pd.read_csv(path, sep='\t', usecols=[key, site, score_field], dtype={site: str})
        table = table[table[key].isin(records[key])].rename(columns={site: 'site', score_field: 'native_score'})
        if key != K:
            table = table.merge(records[[key, K]], on=key, validate='many_to_one')
        chunks.append(table[KEYS + ['native_score']])
    result = pd.concat(chunks, ignore_index=True).drop_duplicates()
    assert not result.duplicated(KEYS).any(), method
    return result


def main():
    feature_dir = ROOT / 'source_feature_definitions'
    blocks = json.loads((feature_dir / 'blocks.json').read_text())
    tpe = sum((blocks[name] for name in ('T', 'MT', 'P_mass', 'P_intensity', 'MP', 'E', 'ME')), [])
    features = read(feature_dir / 'candidate_features.parquet', columns=KEYS + ['dataset', 'fold', 'true_position', CLUSTER] + tpe)
    original = read(S / 'original.parquet')
    states = read(ROOT / 'source_condition_interactions/conditions.parquet').query("partition == 'held_out'")
    assert original.n_phospho.eq(1).all() and set(original.method) == set(SCORE_FIELD)
    rows, audits, calls = [], [], []
    for dataset, cohort in states.groupby('dataset'):
        cohort = cohort.sort_values(K).set_index(K)
        base_features = features[features.dataset.eq(dataset)]
        assert base_features.groupby(CLUSTER).fold.nunique().eq(1).all()
        mask_by_group = {'Overall': np.ones(len(cohort), bool), **{
            group: cohort.group.eq(group).to_numpy() for group in ('G1', 'G2', 'G3', 'G4')}}
        boot = Boot(cohort)
        for method, native in original[original.dataset.eq(dataset)].groupby('method'):
            assert set(native[K]) == set(base_features[K])
            scores = load_scores(native, method)
            frame = base_features.merge(scores, on=KEYS, how='left', validate='one_to_one').sort_values(KEYS)
            assert np.isfinite(frame.native_score).all(), (dataset, method, frame.native_score.isna().sum())
            assert len(scores.merge(base_features[KEYS], on=KEYS)) == len(frame)
            native = native.set_index(K, verify_integrity=True)
            top = frame[frame.native_score.eq(frame.groupby(K).native_score.transform('max'))].groupby(K).site.agg(set)
            target = native.top_isoform_sets.map(lambda value: set(value.split('|')))
            top_match = top.loc[native.index].eq(target)
            for partition, group in native.groupby('partition'):
                audits.append(dict(dataset=dataset, method=method, partition=partition, score_field=SCORE_FIELD[method],
                                   psms=len(group), candidates=frame[K].isin(group.index).sum(),
                                   top_sets_matched=top_match.loc[group.index].sum()))
            original_correct = native.loc[cohort.index, 'correct'].to_numpy(bool)
            raw_correct = top.loc[cohort.index].eq(cohort.true_position.astype(str).map(lambda site: {site})).to_numpy(bool)
            ranked = fit_and_call(frame, ['native_score'] + tpe, cohort.index)
            enhanced = ranked.correct.to_numpy(bool)
            calls.append(ranked.assign(dataset=dataset, method=method).reset_index())
            for condition, mask in mask_by_group.items():
                delta = enhanced.astype(int) - original_correct
                raw_delta = enhanced.astype(int) - raw_correct
                point, interval, _ = boot.calc(np.c_[delta, raw_delta], mask)
                rescue = (mask & enhanced & ~original_correct).sum()
                damage = (mask & original_correct & ~enhanced).sum()
                assert np.isclose(point[0] * mask.sum(), rescue - damage)
                rows.append(dict(dataset=dataset, method=method, condition=condition, n=mask.sum(),
                                 clusters=cohort.loc[mask, CLUSTER].nunique(), original_accuracy=original_correct[mask].mean(),
                                 raw_score_accuracy=raw_correct[mask].mean(), enhanced_accuracy=enhanced[mask].mean(),
                                 gain=point[0], gain_lo=interval[0, 0], gain_hi=interval[1, 0], rescue=rescue, damage=damage,
                                 gain_vs_raw_score=point[1], gain_vs_raw_score_lo=interval[0, 1], gain_vs_raw_score_hi=interval[1, 1]))
            print(dataset, method, 'complete', flush=True)
    (ROOT / DEST).mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    save(results, f'{DEST}/paired_accuracy.csv')
    save(pd.DataFrame(audits), f'{DEST}/score_audit.csv')
    pd.concat(calls, ignore_index=True).to_parquet(ROOT / DEST / 'held_out_calls.parquet', index=False)
    plot(results)


def plot(results):
    plt.rcParams.update({'font.size': 9, 'axes.titleweight': 'normal', 'figure.titleweight': 'normal',
                         'axes.spines.right': False, 'axes.spines.top': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), sharex=True, layout='constrained')
    fig.suptitle('Localization accuracy before and after adding fragment evidence')
    for col, (dataset, frame) in enumerate(results.groupby('dataset')):
        for row, condition in enumerate(('Overall', 'G3')):
            ax = axes[row, col]
            data = frame[frame.condition.eq(condition)].sort_values('method')
            y = np.arange(len(data))
            ax.barh(y - .18, data.original_accuracy * 100, height=.34, label='Original method', color='#71747C', zorder=2)
            ax.barh(y + .18, data.enhanced_accuracy * 100, height=.34, label='Method score + T+P+E', color='#2776A8', zorder=2)
            ax.set(yticks=y, yticklabels=data.method, xlim=(0, 100), xticks=np.arange(0, 101, 20),
                   title=f'{dataset} | {condition} | n = {data.n.iloc[0]:,}')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=.2, zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False, prop={'weight': 'normal'})
    fig.supxlabel('Strict localization accuracy (%)')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(ROOT / DEST / f'all_native_tpe_accuracy.{extension}', dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    main()
