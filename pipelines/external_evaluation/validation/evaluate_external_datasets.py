"""Evaluate the frozen Figure 5 model on the external dataset cohort."""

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
from pathlib import Path

from pipelines.external_evaluation.validation.freeze_external_model import (ARCHIVE, C, DEV, FIG1, K, OUT, ROOT, TARGETS, apply_cal, center,
                    load_scores, np, outcomes, pd, table)


def bootstrap(frame, micro=False):
    # Cluster identical sequences across datasets and related families within each dataset.
    codes, levels = pd.factorize(frame.family, sort=True)
    if len(levels) < 5:
        return np.nan, np.nan
    datasets, names = pd.factorize(frame.dataset, sort=True)
    sums = np.zeros((len(levels), len(names), 2))
    changes = frame.Enhanced_correct.astype(int) - frame.Original_correct.astype(int)
    np.add.at(sums[:,:,0], (codes,datasets), changes)
    np.add.at(sums[:,:,1], (codes,datasets), 1)
    values = []
    rng = np.random.default_rng(20261214)
    for start in range(0, 5000, 100):
        weights = rng.multinomial(len(levels), np.full(len(levels),1/len(levels)), size=100)
        samples = (weights @ sums.reshape(len(levels),-1)).reshape(-1,len(names),2)
        if micro:
            samples = samples.sum(1,keepdims=True)
        samples = samples[(samples[:,:,1] > 0).all(axis=1)]
        values.extend((samples[:,:,0]/samples[:,:,1]).mean(1) * 100)
    return np.quantile(values,[.025,.975]) if len(values) >= 4750 else (np.nan,np.nan)


def assign_families(meta):
    parent = {}
    def find(k):
        parent.setdefault(k,k)
        if parent[k] != k:
            parent[k] = find(parent[k])
        return parent[k]
    for row in meta.itertuples():
        if pd.notna(row.synthetic_family_component) and row.synthetic_family_component:
            a = find(('sequence',row.peptide_sequence))
            b = find((row.dataset,row.synthetic_family_component))
            if a != b:
                parent[max(a,b)] = min(a,b)
    return [str(find(('sequence',s))) for s in meta.peptide_sequence]


def summary(frame,label,macro=False):
    lo,hi = bootstrap(frame,micro=label=='Micro average')
    acc = frame.groupby('dataset')[['Original_correct','Enhanced_correct']].mean().mean() if macro else frame[['Original_correct','Enhanced_correct']].mean()
    return dict(dataset=label,paired_n=len(frame),n_peptide_families=frame.family.nunique(),
                original_pct=100*acc.Original_correct,enhanced_pct=100*acc.Enhanced_correct,
                delta_pp=100*(acc.Enhanced_correct-acc.Original_correct),ci_low_pp=lo,ci_high_pp=hi,
                rescues=(~frame.Original_correct & frame.Enhanced_correct).sum(),
                losses=(frame.Original_correct & ~frame.Enhanced_correct).sum(),
                original_unresolved=(~frame.Original_unique).sum(),enhanced_unresolved=(~frame.Enhanced_unique).sum())


def risk_outputs(calls,cfg):
    curves, points, yields = [],[],[]
    for condition in ('Original','Enhanced'):
        n = len(calls)
        eligible = calls.loc[calls[f'{condition}_unique'] & calls[f'{condition}_confidence'].notna(),
                             [f'{condition}_confidence',f'{condition}_correct']].copy()
        eligible.columns = ['confidence','correct']
        sweep = eligible.groupby('confidence').correct.agg(accepted='size',correct_accepted='sum').sort_index(ascending=False).cumsum().reset_index()
        sweep['incorrect_accepted'] = sweep.accepted - sweep.correct_accepted
        sweep['error_pct'] = 100*sweep.incorrect_accepted/sweep.accepted
        sweep['coverage_pct'] = 100*sweep.accepted/n
        curves.append(sweep.assign(condition=condition,paired_n=n))
        for target in TARGETS:
            cutoff = cfg['conditions'][condition]['thresholds'][str(target)]
            if cutoff is None:
                rec = dict(condition=condition,target_pct=100*target,threshold=np.nan,accepted=np.nan,
                           correct_accepted=np.nan,incorrect_accepted=np.nan,error_pct=np.nan,coverage_pct=np.nan,
                           status='Threshold unavailable')
            else:
                accepted = eligible.loc[eligible.confidence.ge(cutoff)]
                m = len(accepted); correct = int(accepted.correct.sum()); wrong = m-correct
                rec = dict(condition=condition,target_pct=100*target,threshold=cutoff,accepted=m,
                           correct_accepted=correct,incorrect_accepted=wrong,error_pct=100*wrong/m if m else np.nan,
                           coverage_pct=100*m/n,status=('No accepted PSMs' if not m else
                                                       'Achieved' if wrong/m<=target else 'Target not achieved'))
            points.append(dict(**rec,paired_n=n,scoreable_unique_psms=len(eligible),
                               missing_margin_psms=int(calls[f'{condition}_margin'].isna().sum())))
    for target in TARGETS:
        a,b = [next(r for r in points if r['target_pct']==100*target and r['condition']==cond) for cond in ('Original','Enhanced')]
        gain = b['correct_accepted']-a['correct_accepted']
        yields.append(dict(target_pct=100*target,original_correct_accepted=a['correct_accepted'],
                           enhanced_correct_accepted=b['correct_accepted'],net_gain=gain,
                           relative_gain_pct=100*gain/a['correct_accepted'] if a['correct_accepted']>0 else np.nan,
                           both_targets_achieved=a['status']==b['status']=='Achieved'))
    table(pd.concat(curves,ignore_index=True),'external_risk_coverage_sweep')
    table(pd.DataFrame(points),'external_frozen_operating_points')
    table(pd.DataFrame(yields),'external_correct_localization_yield')


def main():
    cfg = json.loads((OUT/'frozen_configuration.json').read_text())
    method = cfg['method']
    alias = {'DeepMS2':'DeepMS2-phospho','Andromeda':'MaxQuant'}.get(method,method)
    meta = pd.read_parquet(FIG1/'plot_data/input_psms.parquet')
    dev = pd.read_csv(ARCHIVE.parent/'Figure4_Targeted_Diagnostic_Information_Utilization/input_manifest/partitions.csv')
    spectral = pd.read_csv(FIG1/'summaries/dataset_spectral_evidence.csv',usecols=[K,'status','theoretical_sdi_count','observed_sdi_count'])
    feature = pd.read_parquet(OUT/'external_T_features.parquet')
    audit = pd.read_table(OUT/'external_feature_audit.tsv')
    ext = meta.loc[~meta.dataset.isin(DEV)].copy().merge(audit,on=[K,'dataset'],validate='one_to_one').merge(spectral,on=K,how='left',validate='one_to_one')
    ext['family'] = assign_families(ext)
    ext['sequence_overlap_development_cohort'] = ext.peptide_sequence.isin(dev.peptide_sequence)
    ext['sequence_overlap_figure1_development_datasets'] = ext.peptide_sequence.isin(meta.loc[meta.dataset.isin(DEV),'peptide_sequence'])
    ext['family_overlap_development_cohort'] = ext.groupby('family').sequence_overlap_development_cohort.transform('any')
    native_all = pd.read_parquet(FIG1/'plot_data/psm_evaluation.parquet')
    native = native_all.loc[native_all[K].isin(ext[K]) & native_all.method.eq(alias)].set_index(K,verify_integrity=True)
    native_available = native.loc[native.prediction_valid & native.method_evaluable & native.truth_verified & native.candidate_set_verified & native.tie_set_complete].reset_index()
    score = load_scores(native_available,method)
    legal = ext.set_index(K).candidate_sites.map(lambda s: set(str(s).split(';')))
    s = score.groupby(K).site.agg(set)
    numeric = score.assign(finite=np.isfinite(score.native_score)).groupby(K).finite.all()
    complete = {pid for pid in s.index if numeric.at[pid] and s.at[pid]==legal.at[pid]}
    ext['native_result_available'] = ext[K].isin(native_available[K])
    ext['native_candidate_scores_complete'] = ext[K].isin(complete)
    ext['valid_truth'] = [str(truth) in legal[pid] and state=='VERIFIED' for pid,truth,state in zip(ext[K],ext.truth_sites,ext.truth_validity)]
    ext['excluded_reason'] = np.select([~ext.valid_truth,~ext.theoretical_features,~ext.native_result_available,~ext.native_candidate_scores_complete],
                                       ['Truth unavailable',ext.reason,'Native call unavailable for selected method','Native candidate scores incomplete'],default='')
    ext['paired'] = ext.excluded_reason.eq('')
    table(ext[[K,'dataset','family','observed_spectrum','standardby_ladder','theoretical_features','status','theoretical_sdi_count',
               'observed_sdi_count','valid_truth','native_result_available','native_candidate_scores_complete','paired','excluded_reason',
               'sequence_overlap_development_cohort','sequence_overlap_figure1_development_datasets','family_overlap_development_cohort']], 'external_psm_eligibility')
    matched = ext.loc[ext.paired].set_index(K)
    scores = (feature.loc[feature[K].isin(matched.index)].merge(score,on=[K,'site'],validate='one_to_one')
              .merge(matched[['truth_sites']].rename(columns={'truth_sites':'true_position'}),left_on=K,right_index=True,validate='many_to_one')
              .sort_values([K,'site']))
    scores['Original'] = scores.native_score
    scores['T'] = (center(scores,cfg['terms']) @ np.array(cfg['weights'])).round(cfg['rounding_decimals'])
    scores['P'] = np.nan
    scores['TP'] = np.nan
    scores.to_parquet(OUT/'external_candidate_scores.parquet',index=False)
    outputs = []
    for condition, field in [('Original','Original'),('Enhanced','T')]:
        pred = outcomes(scores,scores[field], native.top_isoform_sets if condition=='Original' else None)
        pred['confidence'] = apply_cal(cfg['conditions'][condition]['calibration'],pred.margin).where(pred.unique)
        outputs.append(pred.add_prefix(condition+'_'))
    calls = matched[['dataset','family','truth_sites','sequence_overlap_development_cohort','family_overlap_development_cohort']].join(outputs)
    assert calls.Original_correct.eq((native.is_correct & native.tie_count.eq(1)).reindex(calls.index)).all()
    assert not calls[['Original_correct','Enhanced_correct']].isna().any().any()
    calls.reset_index().to_parquet(OUT/'external_localization_outcomes.parquet',index=False)
    results = [summary(f,ds) for ds,f in calls.groupby('dataset',sort=False)]
    assert len(results)==8
    results += [summary(calls,'Macro average',macro=True),summary(calls,'Micro average')]
    table(pd.DataFrame(results),'external_paired_accuracy')
    disjoint = calls.loc[~calls.family_overlap_development_cohort].copy()
    sensitivity = [summary(f, ds) for ds, f in disjoint.groupby('dataset', sort=False)]
    if len(sensitivity) == len(results) - 2:
        sensitivity.append(summary(disjoint, 'Macro average', macro=True))
    sensitivity.append(summary(disjoint, 'Micro average'))
    table(pd.DataFrame(sensitivity), 'external_accuracy_without_development_family_overlap')
    stats = []
    for ds, subset in ext.groupby('dataset',sort=False):
        pred_paths = sorted(p for p in (ROOT/'results'/ds).rglob('*') if p.is_file() and
                            ('pdeep3_predictions' in p.name.lower() or p.name.endswith('.prediction.ions.json')))
        deepms2_files = sorted((ROOT/'results/three_methods_reproduction/DeepMS2-phospho'/ds).glob('full/msp/*.prediction.ions.json'))
        deepflr_paths = native_all.loc[native_all.dataset.eq(ds) & native_all.method.eq('DeepFLR'), 'native_prediction_source'].dropna().unique()
        deepflr_files = sorted({f for path in deepflr_paths if path for f in Path(path).glob('*reference_arrays.npz')})
        stats.append(dict(dataset=ds,input_psms=len(subset),spectra=subset.observed_spectrum.sum(),verified_truth=subset.valid_truth.sum(),
                          legal_standardby_candidate_ladders=subset.standardby_ladder.sum(),original_calls=subset.native_result_available.sum(),
                          complete_original_scores=subset.native_candidate_scores_complete.sum(),figure1_baseline_sd_is=subset.observed_sdi_count.notna().sum(),
                          frozen_t_features=subset.theoretical_features.sum(),paired_psms=subset.paired.sum(),excluded_psms=(~subset.paired).sum(),
                          pdeep3_file_count=len(pred_paths),pdeep3_source_example=str(pred_paths[0]) if pred_paths else '',
                          deepms2_ion_json_count=len(deepms2_files),deepms2_source_example=str(deepms2_files[0]) if deepms2_files else '',
                          deepflr_reference_array_count=len(deepflr_files),deepflr_source_example=str(deepflr_files[0]) if deepflr_files else '',
                          p_compatible_features=0,tp_compatible_features=0,sequence_overlap_development=subset.sequence_overlap_development_cohort.sum(),
                          family_overlap_development=subset.family_overlap_development_cohort.sum(),
                          sequence_overlap_in_paired=subset.loc[subset.paired,'sequence_overlap_development_cohort'].sum(),
                          family_overlap_in_paired=subset.loc[subset.paired,'family_overlap_development_cohort'].sum()))
    table(pd.DataFrame(stats),'dataset_availability_audit')
    table(ext.loc[~ext.paired].groupby(['dataset','excluded_reason']).size().rename('excluded_psms').reset_index(),'exclusion_counts')
    risk_outputs(calls,cfg)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == '__main__':
    main()
