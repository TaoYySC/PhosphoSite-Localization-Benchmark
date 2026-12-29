"""Summarize archived Figure 5 predictions without rescoring candidates."""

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
import hashlib
import json
import numpy as np
import pandas as pd

OUT = DATA / "Figure5_Extended_Final"
ROOT = DATA
SOURCE = ROOT / 'Figure5_Reproducibility'
MAIN = ROOT / 'results/manuscript_figures/main'
PAIRS = MAIN / 'Figure2_SpectralEvidence/candidate_aware_sdi_20261204_140544/plot_data/candidate_pair_sdi_metrics.parquet'
PARTITIONS = MAIN / 'Figure4_Targeted_Diagnostic_Information_Utilization/input_manifest/partitions.csv'
THRESHOLD = MAIN / 'Figure3_Mechanistic_Rescue/quadrant_analysis/configs/threshold_selection.json'
STRATEGIES = ['T', 'P', 'TP']
STATES = ['Top tie', 'Wrong', 'Correct']


def save(frame, name):
    frame.to_csv(OUT / f'{name}.tsv', sep='\t', index=False, na_rep='NA')


def assign_groups(frame):
    pairs = pd.read_parquet(PAIRS, columns=['dataset', 'psm_id', 'true_sites', 'alternative_sites', 'pair_id', 'theoretical_sdi_count', 'observed_sdi_count', 'sdi_coverage'])
    pairs['alternative_position'] = pairs.alternative_sites.astype(int)
    selected = pairs.sort_values(['theoretical_sdi_count', 'alternative_position']).drop_duplicates('psm_id')
    theory = selected.theoretical_sdi_count
    coverage = selected.sdi_coverage
    cutoff = json.loads(THRESHOLD.read_text())['selected_coverage_threshold']
    selected['group'] = np.select([(theory.between(1,3)) & coverage.le(cutoff),
                                   (theory.between(1,3)) & coverage.gt(cutoff),
                                   (theory.ge(4)) & coverage.le(cutoff),
                                   (theory.ge(4)) & coverage.gt(cutoff), theory.eq(0)],
                                  ['G1','G2','G3','G4','Zero theory'], default='Undefined')
    reference = pd.read_csv(PARTITIONS).merge(selected, on=['dataset','psm_id'], validate='one_to_one')
    assert len(reference) == len(pd.read_csv(PARTITIONS)) == 21791
    for col in ['group','theoretical_sdi_count','observed_sdi_count','pair_id']:
        assert reference[f'{col}_x'].eq(reference[f'{col}_y']).all(), col
    cohort = frame[['psm_id','dataset','family','fold','truth_sites']].drop_duplicates()
    cohort = cohort.merge(selected, how='left', on=['psm_id','dataset'], validate='one_to_one')
    assert cohort.truth_sites.astype(str).eq(cohort.true_sites.astype(str)).all()
    assert cohort.group.notna().all()
    return cohort


def fraction(top, truth):
    choices = top.split('|')
    return (1 / len(choices)) if str(truth) in choices else 0.


def interval(parts, macro=False):
    # Hold the participating datasets fixed and resample peptide families within each dataset.
    rng = np.random.default_rng(20261217)
    estimates = []
    for part in parts:
        clustered = part.groupby('family').value.agg(['sum','size']).to_numpy()
        groups = len(clustered)
        if groups < 5:
            return np.nan, np.nan
        draws = rng.multinomial(groups, np.full(groups, 1/groups), size=2000) @ clustered
        estimates.append(draws[:,0] / draws[:,1])
    return np.quantile(np.mean(estimates, axis=0), [.025,.975]) * 100


def summary(frame, keys, endpoint, expected):
    records = []
    for key, block in frame.groupby(keys, sort=False):
        parts = {ds: sub for ds, sub in block.groupby('dataset')}
        for ds in [*expected, 'Macro average', 'Micro average']:
            part = parts.get(ds, block.iloc[:0]) if ds in expected else block
            by_ds = list(parts.values()) if ds == 'Macro average' else [part]
            lo,hi = interval(by_ds) if len(part) else (np.nan,np.nan)
            cols = ['value','original','enhanced']
            means = (part.groupby('dataset')[cols].mean().mean() if ds == 'Macro average' else part[cols].mean()) * 100
            families = part[['dataset','family']].drop_duplicates().shape[0]
            records.append(dict(zip(keys, key), dataset=ds, n=len(part), families=families,
                                contributing_datasets=part.dataset.nunique(), original_pct=means.original,
                                enhanced_pct=means.enhanced, estimate=means.value, ci_low=lo, ci_high=hi,
                                numerator=int(part.enhanced.sum()) if endpoint == 'conditional' else np.nan,
                                sparse=bool(len(part) and (len(part)<30 or families<5))))
    return pd.DataFrame(records)


def main():
    data = pd.read_parquet(SOURCE / 'paired_psm_outcomes.parquet')
    old = pd.read_table(SOURCE / 'paired_accuracy.tsv')
    coverage = pd.read_table(SOURCE / 'dataset_evaluation_coverage.tsv')
    datasets = coverage.dataset.tolist()
    pred = pd.read_table(SOURCE / 'prediction_coverage.tsv')
    for ds in coverage.loc[coverage.evaluated_psms.eq(0),'dataset']:
        unavailable = pred[pred.dataset.eq(ds)]
        assert len(unavailable) and unavailable.status.eq('Unsupported chemistry').all()
    coverage['status'] = np.where(coverage.evaluated_psms.gt(0), 'Evaluated', 'Isotopic labels unsupported by archived P definition')
    save(coverage,'dataset_coverage')
    groups = assign_groups(data)
    save(groups,'psm_information_groups')
    composition = groups.groupby(['dataset','group']).agg(n=('psm_id','size'), families=('family','nunique'))
    composition = composition.reindex(pd.MultiIndex.from_product([datasets,['G1','G2','G3','G4','Zero theory','Undefined']],names=['dataset','group']),fill_value=0)
    save(composition.reset_index(),'information_group_coverage')
    data = data.merge(groups[['psm_id','group']],on='psm_id',validate='many_to_one')
    data['original_credit'] = [fraction(top,t) for top,t in zip(data.Original_top_set,data.truth_sites)]
    data['enhanced_credit'] = [fraction(top,t) for top,t in zip(data.Enhanced_top_set,data.truth_sites)]
    assert data.original_credit.eq(1).eq(data.Original_correct).all()
    assert data.enhanced_credit.eq(1).eq(data.Enhanced_correct).all()
    data['state'] = np.select([data.Original_correct,data.original_credit.gt(0)],['Correct','Top tie'],default='Wrong')
    data['original'] = data.Original_correct.astype(int)
    data['enhanced'] = data.Enhanced_correct.astype(int)
    data['value'] = data.enhanced - data.original
    data['rescued'] = data.original.eq(0) & data.enhanced.eq(1)
    data['lost'] = data.original.eq(1) & data.enhanced.eq(0)
    audit = data.groupby(['method','strategy','dataset']).agg(paired_n=('psm_id','size'), original_pct=('original','mean'), enhanced_pct=('enhanced','mean'), delta_pp=('value','mean'), rescues=('rescued','sum'), losses=('lost','sum'))
    audit[['original_pct','enhanced_pct','delta_pp']] *= 100
    reference = old[old.dataset.isin(datasets)].set_index(audit.index.names).loc[audit.index,audit.columns]
    np.testing.assert_allclose(audit, reference, atol=1e-10)
    assert data.groupby(['method','strategy']).psm_id.nunique().eq(len(groups)).all()
    full_index = pd.MultiIndex.from_product([data.method.unique(),STRATEGIES,[*datasets,'Macro average','Micro average']],names=['method','strategy','dataset'])
    absolute = old.set_index(full_index.names).reindex(full_index).reset_index()
    save(absolute,'absolute_accuracy')
    stratified = summary(data,['method','strategy','group'],'gain',datasets)
    save(stratified,'information_condition_accuracy')
    conditional = summary(data.assign(value=data.enhanced),['method','strategy','state'],'conditional',datasets)
    idx = pd.MultiIndex.from_product([data.method.unique(),STRATEGIES,STATES,[*datasets,'Macro average','Micro average']],names=['method','strategy','state','dataset'])
    conditional = conditional.set_index(idx.names).reindex(idx).reset_index()
    valid = conditional[conditional.dataset.isin(datasets)]
    rescue = valid[valid.state.ne('Correct')].groupby(audit.index.names).numerator.sum().reindex(audit.index)
    retention = valid[valid.state.eq('Correct')].set_index(audit.index.names).reindex(audit.index)
    np.testing.assert_array_equal(rescue,audit.rescues)
    np.testing.assert_array_equal(retention.n.fillna(0)-retention.numerator.fillna(0),audit.losses)
    save(conditional,'conditional_rates')
    data['archived_original_state'] = np.select(
        [data.original.eq(1), data.Original_unique, data.original_credit.gt(0)],
        ['Correct unique','Wrong unique','Top tie includes truth'], default='Top tie excludes truth')
    data['archived_enhanced_state'] = np.select(
        [data.enhanced.eq(1),data.Enhanced_unique], ['Correct unique','Wrong unique'], default='Top tie')
    rebuilt = data.groupby(['method','strategy','dataset','archived_original_state','archived_enhanced_state']).size()
    existing = pd.read_table(SOURCE/'rescue_damage_transitions.tsv').set_index(
        ['method','strategy','dataset','original_state','enhanced_state']).n
    pd.testing.assert_series_equal(rebuilt.sort_index(), existing.sort_index(), check_names=False)
    for name, reduction in [('Macro average',lambda a: a.groupby('dataset').value.mean().mean()),
                            ('Micro average',lambda a: a.value.mean())]:
        gain = data.groupby(['method','strategy']).apply(reduction)*100
        archived_gain = old[old.dataset.eq(name)].set_index(gain.index.names).delta_pp
        np.testing.assert_allclose(gain,archived_gain.reindex(gain.index),atol=1e-10)
    save(pd.DataFrame([
        {'check':'Dataset-level strict accuracy and rescue or damage','records':len(audit),'status':'PASS'},
        {'check':'Archived transition cells','records':len(existing),'status':'PASS'},
        {'check':'Macro and micro gains','records':54,'status':'PASS'},
        {'check':'Historical Figure 4 selected pair, SDI counts and group','records':21791,'status':'PASS'},
        {'check':'External PSM matched to its archived baseline group','records':len(groups),'status':'PASS'},
    ]),'reconciliation_checks')

    tie_data = data.assign(strict_original=data.original*100,strict_enhanced=data.enhanced*100,strict_gain=data.value*100,
                           fractional_original=data.original_credit*100,fractional_enhanced=data.enhanced_credit*100,
                           fractional_gain=(data.enhanced_credit-data.original_credit)*100)
    metrics = ['strict_original','strict_enhanced','strict_gain','fractional_original','fractional_enhanced','fractional_gain']
    rows = []
    for (method,strategy), part in tie_data.groupby(['method','strategy']):
        for ds in [*datasets,'Macro average','Micro average']:
            sub = part[part.dataset.eq(ds)] if ds in datasets else part
            entry = sub.groupby('dataset')[metrics].mean().mean() if ds == 'Macro average' else sub[metrics].mean()
            rows.append(dict(method=method,strategy=strategy,dataset=ds,n=len(sub),**entry.to_dict(), fractional_minus_strict=entry.fractional_gain-entry.strict_gain))
    save(pd.DataFrame(rows),'top_tie_sensitivity')
    loo, bounds = [], []
    for (method,strategy), part in old[old.dataset.isin(datasets)].groupby(['method','strategy']):
        values = part.set_index('dataset').delta_pp
        excluded = {ds: values.drop(ds).mean() for ds in values.index}
        macro, micro = values.mean(), np.average(part.delta_pp,weights=part.paired_n)
        loo.extend(dict(method=method,strategy=strategy,excluded_dataset=ds,estimate=v) for ds,v in excluded.items())
        bounds.append(dict(method=method,strategy=strategy,macro=macro,micro=micro,loo_min=min(excluded.values()),loo_max=max(excluded.values()),
                           sign_changes=any(np.sign(v)*np.sign(macro)<0 for v in excluded.values())))
    save(pd.DataFrame(loo),'dataset_omission_estimates')
    save(pd.DataFrame(bounds),'dataset_weighting_sensitivity')
    dispersion = absolute.drop_duplicates(['method','dataset']).groupby('dataset').original_pct.agg(['min','max','std']).assign(condition='Original').reset_index()
    combined = absolute.groupby(['dataset','strategy']).enhanced_pct.agg(['min','max','std']).reset_index().rename(columns={'strategy':'condition'})
    dispersion = pd.concat([dispersion,combined]); dispersion['range_pp']=dispersion['max']-dispersion['min']
    save(dispersion,'between_method_dispersion')
    source_files = [PAIRS, PARTITIONS, THRESHOLD, SOURCE/'paired_accuracy.tsv', SOURCE/'paired_psm_outcomes.parquet', SOURCE/'rescue_damage_transitions.tsv',SOURCE/'dataset_evaluation_coverage.tsv',SOURCE/'prediction_coverage.tsv',
                    *sorted(SOURCE.glob('Fig5*'))]
    save(pd.DataFrame([{'file':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in source_files]),'source_provenance')
    print(composition.to_string())


if __name__ == '__main__':
    main()
