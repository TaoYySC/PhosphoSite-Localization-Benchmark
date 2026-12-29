#!/usr/bin/env python3
"""Reproducible Figure 1 statistics from the corrected ten-dataset revision."""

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

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import html
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.modules.setdefault('figure1_ten_dataset',sys.modules[__name__])
sys.modules.setdefault('ten_dataset_accuracy',sys.modules[__name__])

ROOT=DATA
BASE=ROOT/'results/nine_method_benchmark/input_revision_v2'
OUT=ROOT/'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2'
METHODS=['PhosphoRS','AScorePro','PTMProphet','LuciPHOr2','DeepFLR','DeepMS2-phospho','PhosSight','DeepRescore2','MaxQuant']
DATASETS=['PXD000138','PXD031171','PXD006722','PXD007058','PXD014525','PXD028601','PXD008707','PXD013210','PXD004573','PXD000759']
HEAVY={'PXD006722','PXD004573'}
COLORS=dict(zip(METHODS,['#4E79A7','#F28E2B','#59A14F','#E15759','#B07AA1','#76B7B2','#EDC948','#9C755F','#607080']))
CONF_KEYS=['probability_margin','deltaScore','score_margin','delta_score','raw_score','top_score','best_score']

def write(name,frame,folder='summaries'):
    path=OUT/folder/name;path.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(frame,pd.DataFrame):frame=pd.DataFrame(frame)
    if path.suffix=='.parquet':frame.to_parquet(path,index=False)
    else:frame.to_csv(path,index=False,na_rep='NA')
    return frame

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def sites(x):return tuple(int(v) for v in str(x).split(';') if v and v!='nan')
def mean(x):return float(np.mean(x)) if len(x) else np.nan

def initialize():
    for name in ['summaries','plot_data','figures','audits','reports','configs']:(OUT/name).mkdir(parents=True,exist_ok=True)
    config=dict(methods=METHODS,datasets=DATASETS,colors=COLORS,
        primary_macro_datasets=DATASETS,
        primary_macro_scope='All ten datasets for all nine methods, per user instruction; heavy DeepFLR remains a declared exploratory adapter configuration',
        primary_accuracy_cohort='nine-method common evaluable PSM intersection',
        site_identity='dataset|stripped_peptide_sequence|one_based_position',
        site_confidence_aggregation='maximum native PSM confidence over predicted-site support, without truth selection',
        top1_ties='lexicographically smallest complete tied isoform, independently of truth; also report uniform tie expectation',
        sample_sd_ddof=1,low_support_n=50,formal_runtime_repeats_requested_by_user=1,
        runtime='No historical/component-reuse times presented as equal-resource full-run timing',
        figure2_figure3_experiments_executed=False)
    (OUT/'configs/analysis_config.json').write_text(json.dumps(config,indent=2)+'\n')

def load_snapshot(datasets,methods,force=False):
    target=OUT/'plot_data/psm_evaluation.parquet';feature=OUT/'plot_data/input_psms.parquet'
    with (BASE/'.expanded_results.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        source=pd.read_csv(BASE/'current_view_v2/selected_results.csv')
        source=source[source.dataset.isin(datasets)&source.method.isin(methods)]
        inventory=[]
        for r in source.itertuples():
            p=Path(r.source)/'evaluation/psm_results.parquet'
            inventory.append(dict(dataset=r.dataset,method=r.method,input_path=str(p),sha256=digest(p),method_variant=r.method_variant))
        signature=hashlib.sha256(json.dumps(dict(sources=inventory,analysis_revision='all_ten_native_luciphor_delta_v1'),sort_keys=True).encode()).hexdigest()
        marker=OUT/'audits/source_snapshot.json'
        if not force and marker.exists() and target.exists():
            previous=json.loads(marker.read_text())
            if previous.get('signature')==signature and all(digest(r['input_path'])==r['sha256'] for r in previous.get('auxiliary_source_files',[])):
                return pd.read_parquet(feature),pd.read_parquet(target)
        inputs=[];frames=[]
        for ds in datasets:
            inp=BASE/'full_inputs'/ds
            x=pd.read_csv(inp/'benchmark_psm.tsv',sep='\t',keep_default_na=False,dtype=str)
            for column in ['charge','n_phospho','candidate_count','native_scan','precursor_mz']:
                x[column]=pd.to_numeric(x[column],errors='raise')
            truth=pd.read_csv(inp/'verified_truth.tsv',sep='\t',keep_default_na=False)
            assert not x.psm_id.duplicated().any() and set(x.psm_id)==set(truth.psm_id)
            t=truth.set_index('psm_id')
            assert truth.truth_validity.eq('VERIFIED').all(),ds
            x['truth_sites']=x.psm_id.map(t.true_phospho_sites).astype(str)
            x['truth_evidence_level']=x.psm_id.map(t.truth_evidence_level)
            x['truth_validity']=x.psm_id.map(t.truth_validity)
            x['dataset']=ds
            inputs.append(x)
            for m in methods:
                selected=source[(source.dataset==ds)&(source.method==m)]
                assert len(selected)==1,(ds,m)
                f=pd.read_parquet(Path(selected.iloc[0].source)/'evaluation/psm_results.parquet')
                assert len(f)==len(x) and set(f.psm_id)==set(x.psm_id)
                f=f.set_index('psm_id').loc[x.psm_id].reset_index()
                assert (f.spectrum_id.to_numpy()==x.spectrum_id.to_numpy()).all()
                assert (f.peptide_sequence.to_numpy()==x.peptide_sequence.to_numpy()).all()
                assert (f.charge.astype(int).to_numpy()==x.charge.astype(int).to_numpy()).all()
                assert (f.truth_sites.astype(str).to_numpy()==x.truth_sites.to_numpy()).all()
                frames.append(f)
        inputs=pd.concat(inputs,ignore_index=True);long=pd.concat(frames,ignore_index=True)
        common=long.groupby(['dataset','psm_id']).method_evaluable.agg(['all','count'])
        common_ids=set(common[(common['all'])&(common['count']==len(methods))].index)
        long['common_evaluable']=[(d,p) in common_ids for d,p in zip(long.dataset,long.psm_id)]
        inputs['common_evaluable']=[(d,p) in common_ids for d,p in zip(inputs.dataset,inputs.psm_id)]
        inputs['primary_macro_dataset']=True
        from pipelines.localization_benchmark.luciphor_native_scores import apply as recover_native_scores
        long,auxiliary_sources=recover_native_scores(long,OUT,digest)
        write('input_psms.parquet',inputs,'plot_data');write('psm_evaluation.parquet',long,'plot_data')
        write('source_inventory.csv',inventory,'audits')
        marker.write_text(json.dumps(dict(signature=signature,total_input_psms=len(inputs),prediction_rows=len(long),
            source_files=inventory,auxiliary_source_files=auxiliary_sources,historical_results_overwritten=False),indent=2)+'\n')
        return inputs,long

def inventory(datasets,methods):
    names=['workflow','dataset_characteristics','localization_accuracy','flr_retention','site_recovery','site_controlled_flr','peptide_characteristics','psm_support','runtime','localization_coverage','error_distance','reproducibility','threshold_transferability']
    old=CODE/'pipelines/localization_benchmark'
    legacy=list(old.glob('*.py'))
    write('analysis_inventory.csv',[dict(analysis_name=name,dataset=ds,method=m,
        input_path=str(BASE/'assembled_results'/ds/m/'evaluation/psm_results.parquet'),
        result_path=str(OUT),existing_script=';'.join(map(str,legacy)),
        configuration=str(OUT/'configs/analysis_config.json'),completion_status='COMPUTED_WHERE_SUPPORTED_SEE_ANALYSIS_STATUS',
        reusability='Native PSM predictions reused; legacy statistics superseded by new cohort',required_update='Ten datasets; MaxQuant replaces historical Prosit-PTM; no panel labels')
        for name in names for ds in datasets for m in methods],'audits')
    write('legacy_style_inventory.csv',[dict(source=str(p),reused='Style reference only',reason='Old cohorts, obsolete Prosit-PTM and panel labels not copied') for p in legacy],'audits')
    write('workflow.csv',[dict(order=i+1,step=s) for i,s in enumerate(['Synthetic phosphopeptide datasets','RAW data processing','Peptide identification','Ground truth mapping','Unified PSM cohort','Candidate localization generation','Nine localization methods','PSM level evaluation','Site level evaluation','Confidence threshold evaluation','Computational efficiency'])],'plot_data')

def feature_frame(inputs):
    from pyteomics.mass import std_aa_mass
    records=[]
    for r in inputs.to_dict('records'):
        seq=r['peptide_sequence'];candidate=sites(r['candidate_sites']);truth=sites(r['truth_sites']);dist=np.diff(candidate)
        mods=json.loads(r['other_modifications']);length=len(seq)
        events=[seq[p-1] for p in truth]
        records.append(dict(dataset=r['dataset'],psm_id=r['psm_id'],spectrum_id=r['spectrum_id'],raw_file=r['raw_file'],
            run_id=str(r['run_id']),native_scan=int(r['native_scan']),sequence=seq,charge=int(r['charge']),length=length,
            precursor_mz=float(r['precursor_mz']),source_precursor_neutral_mass=(float(r['precursor_mz'])-1.007276466621)*int(r['charge']),
            theoretical_neutral_peptide_mass=sum(std_aa_mass[a] for a in seq)+18.010564684+int(r['n_phospho'])*79.966331+sum(float(m['mass_delta']) for m in mods),
            n_phospho=int(r['n_phospho']),candidate_site_count=len(candidate),candidate_peptidoform_count=int(r['candidate_count']),
            truth_sites=r['truth_sites'],phosphopeptidoform=seq+'|'+r['truth_sites']+'|'+json.dumps(mods,sort_keys=True),
            modification_signature=json.dumps(mods,sort_keys=True),other_modification_names=';'.join(sorted({m['name'] for m in mods})) or 'None',
            minimum_candidate_site_distance=float(min(dist)) if len(dist) else np.nan,
            mean_adjacent_candidate_site_distance=mean(dist),adjacent_candidate_proportion=mean(dist==1),
            sty_density=len(candidate)/length,phosphorylation_occupancy=int(r['n_phospho'])/len(candidate),
            potential_tryptic_missed_cleavages=sum(seq[i] in 'KR' and seq[i+1]!='P' for i in range(length-1)),
            pS=events.count('S'),pT=events.count('T'),pY=events.count('Y'),
            eligible_S=sum(seq[p-1]=='S' for p in candidate),eligible_T=sum(seq[p-1]=='T' for p in candidate),eligible_Y=sum(seq[p-1]=='Y' for p in candidate),
            peptide_length_bin='≤12' if length<=12 else '13–18' if length<=18 else '≥19',
            precursor_charge_bin=str(r['charge'])+'+' if int(r['charge'])<4 else '≥4+',
            candidate_site_bin='2' if len(candidate)==2 else '3–4' if len(candidate)<=4 else '5–6' if len(candidate)<=6 else '≥7',
            candidate_peptidoform_bin='2' if int(r['candidate_count'])==2 else '3–5' if int(r['candidate_count'])<=5 else '6–10' if int(r['candidate_count'])<=10 else '≥11',
            phosphorylation_multiplicity_bin=str(r['n_phospho']) if int(r['n_phospho'])<3 else '≥3',
            phosphorylation_residue_bin='p'+events[0] if len(events)==1 else 'Multiple',
            primary_macro_dataset=r['primary_macro_dataset'],common_evaluable=r['common_evaluable']))
    f=pd.DataFrame(records)
    multiplicity=f.groupby(['dataset','sequence','n_phospho']).truth_sites.nunique()
    f['observed_positional_isomer_multiplicity']=[multiplicity.loc[(d,s,n)] for d,s,n in zip(f.dataset,f.sequence,f.n_phospho)]
    write('dataset_peptide_composition.parquet',f,'plot_data')
    write('dataset_localization_complexity.csv',f[['dataset','psm_id','candidate_site_count','candidate_peptidoform_count','minimum_candidate_site_distance','mean_adjacent_candidate_site_distance','adjacent_candidate_proportion','sty_density','phosphorylation_occupancy','observed_positional_isomer_multiplicity']])
    scale=[];conditions=[]
    for ds,g in f.groupby('dataset',sort=False):
        assets=pd.read_csv(BASE/'full_inputs'/ds/'common/run_assets.tsv',sep='\t',keep_default_na=False,dtype={'run_id':str})
        total_ms2=0;metadata_complete=True
        for a in assets.to_dict('records'):
            p=Path(a.get('metadata_path',''))
            values={}
            if p.is_file():
                for line in p.read_text(errors='replace').splitlines():
                    if '=' in line:
                        k,v=line.split('=',1);values[k.strip()]=v.strip()
            rawms2=values.get('Number of MS2 spectra')
            if rawms2 is not None:total_ms2+=int(rawms2)
            else:metadata_complete=False
            conditions.append(dict(dataset=ds,raw_file=a['raw_file'],raw_path=a.get('raw_path'),metadata_path=str(p),
                acquisition_mode='DDA_CONFIRMED_CURRENT_COHORT',mass_spectrometer=values.get('Instrument name'),
                fragmentation_method=a.get('fragmentation_method') or None,collision_energy=a.get('normalized_collision_energy') or None,
                msms_resolution=None,precursor_isolation_window=None,protease=None,sample_design='Synthetic phosphopeptide source; see frozen truth provenance',
                fragment_mass_tolerance_da=.02,tolerance_role='Benchmark spectral-evidence analysis setting, not acquisition metadata',
                publication=None,msms_spectra_in_source_metadata=int(rawms2) if rawms2 else None))
        true_sites={(s,p) for s,t in zip(g.sequence,g.truth_sites) for p in sites(t)}
        scale.append(dict(dataset=ds,input_psms=len(g),verified_truth_psms=len(g),common_evaluable_psms=int(g.common_evaluable.sum()),
            common_fraction=g.common_evaluable.mean(),processed_source_files=len(assets),
            source_msms_spectra=total_ms2 if metadata_complete else None,source_msms_count_status='COMPLETE' if metadata_complete else 'NA_INCOMPLETE_SOURCE_METADATA',
            unique_peptide_sequences=g.sequence.nunique(),unique_phosphopeptidoforms=g.phosphopeptidoform.nunique(),unique_phosphosites=len(true_sites),
            psm_per_phosphopeptidoform=len(g)/g.phosphopeptidoform.nunique(),psm_per_true_phosphosite=sum(g.n_phospho)/len(true_sites),
            site_unit='dataset|peptide sequence|position; no inferred protein mapping',primary_macro_dataset=True))
    write('dataset_scale.csv',scale);write('dataset_acquisition_conditions.csv',conditions)
    unique=f.drop_duplicates(['dataset','phosphopeptidoform'])
    write('dataset_phosphorylation_residue_composition.csv',pd.concat([
        f.groupby('dataset')[['pS','pT','pY']].sum().assign(weighting='PSM truth-site events').reset_index(),
        unique.groupby('dataset')[['pS','pT','pY']].sum().assign(weighting='Unique phosphopeptidoform truth-site events').reset_index()]))
    return f

def accuracy(long):
    rows=[];coverage=[]
    for (ds,m),g in long.groupby(['dataset','method'],sort=False):
        valid=g[g.method_evaluable];common=valid[valid.common_evaluable];unique=valid[valid.tie_count==1]
        rows.append(dict(dataset=ds,method=m,input_psms=len(g),evaluable_psms=len(valid),common_evaluable_psms=len(common),
            common_correct_psms=int(common.is_correct.sum()),correct_psms=int(valid.is_correct.sum()),incorrect_psms=len(valid)-int(valid.is_correct.sum()),
            common_accuracy=common.is_correct.mean(),method_specific_accuracy=valid.is_correct.mean(),
            full_input_correct_localization_yield=valid.is_correct.sum()/len(g),unique_localization_accuracy=unique.is_correct.mean(),
            tie_aware_expected_accuracy=valid.expected_correct_credit.mean(),tied_localization_rate=valid.tie_count.gt(1).mean(),
            localization_coverage=len(valid)/len(g),primary_macro_dataset=True,
            method_variant='|'.join(sorted(g.native_method_variant.fillna('').unique())),
            heavy_deepflr_status='EXPLORATORY_ONLY' if ds in HEAVY and m=='DeepFLR' else 'DECLARED_CONFIGURATION'))
        categories=np.select([g.method_supported.eq(False),g.prediction_valid&~g.tie_set_complete,
            g.method_evaluable&g.tie_count.eq(1),g.method_evaluable&g.tie_count.gt(1)],
            ['Unsupported PSM','Unresolved tie status','Unique localization','Tied localization'],default='Other missing or invalid result')
        for status in ['Unique localization','Tied localization','Unsupported PSM','Other missing or invalid result','Unresolved tie status']:
            n=int(sum(categories==status));coverage.append(dict(dataset=ds,method=m,status=status,psms=n,fraction=n/len(g)))
    a=write('localization_accuracy_by_dataset.csv',rows);write('localization_coverage_by_dataset.csv',coverage)
    summaries=[]
    for scope,subset in [('primary_all_ten_declared_variants',a[a.primary_macro_dataset]),('all_ten_declared_variants',a)]:
        for m,g in subset.groupby('method',sort=False):
            v=g.common_accuracy.dropna()
            summaries.append(dict(scope=scope,method=m,macro_accuracy=v.mean(),sd=v.std(ddof=1),median=v.median(),minimum=v.min(),maximum=v.max(),
                valid_datasets=len(v),micro_accuracy=g.common_correct_psms.sum()/g.common_evaluable_psms.sum(),
                datasets=';'.join(g.dataset)))
    write('localization_accuracy_summary.csv',summaries)
    missing=long[~long.method_evaluable].groupby(['dataset','method','charge','exclusion_reason'],dropna=False).size().reset_index(name='psms')
    write('localization_missing_reason.csv',missing)

def threshold_table(data,score='confidence',correct='is_correct'):
    x=data[[score,correct]].copy().dropna(subset=[score]);x[correct]=x[correct].astype(bool)
    if x.empty:return pd.DataFrame(columns=['threshold','retained','correct','incorrect','empirical_flr'])
    g=x.groupby(score,sort=True)[correct].agg(['count','sum']).sort_index(ascending=False)
    count=g['count'].cumsum();good=g['sum'].cumsum()
    return pd.DataFrame(dict(threshold=g.index,retained=count.to_numpy(),correct=good.to_numpy(),incorrect=(count-good).to_numpy(),empirical_flr=((count-good)/count).to_numpy()))

def choose_threshold(curve,alpha):
    good=curve[curve.empirical_flr<=alpha+1e-12]
    return good.iloc[-1] if len(good) else None

def flr_and_sites(inputs,long):
    curves=[];thresholds=[];sitemetrics=[];sitecontrolled=[];supportrows=[];site_records=[]
    input_map={ds:g for ds,g in inputs.groupby('dataset',sort=False)}
    for (ds,m),g in long.groupby(['dataset','method'],sort=False):
        eligible=input_map[ds];valid=g[g.method_evaluable];curve=threshold_table(valid)
        curve['retention']=curve.retained/len(eligible);curve['dataset']=ds;curve['method']=m;curves.append(curve)
        for alpha in [.01,.05,.1]:
            chosen=choose_threshold(curve,alpha)
            thresholds.append(dict(dataset=ds,method=m,target_flr=alpha,retained=int(chosen.retained) if chosen is not None else 0,
                correct=int(chosen.correct) if chosen is not None else 0,incorrect=int(chosen.incorrect) if chosen is not None else 0,
                threshold=chosen.threshold if chosen is not None else None,achieved_flr=chosen.empirical_flr if chosen is not None else None,
                retention=chosen.retained/len(eligible) if chosen is not None else 0,full_input_psms=len(eligible),
                evaluation_type='Retrospective truth-based threshold selection; complete equal-confidence blocks'))
        truth_counter=Counter((r.peptide_sequence,p) for r in eligible.itertuples() for p in sites(r.truth_sites))
        truth=set(truth_counter);evidence={}
        for r in valid.itertuples():
            for p in sites(r.predicted_sites):
                key=(r.peptide_sequence,p);conf=float(r.confidence)
                evidence[key]=max(evidence.get(key,-np.inf),conf)
        pred=set(evidence);correct=truth&pred;precision=len(correct)/len(pred) if pred else np.nan;recall=len(correct)/len(truth)
        sitemetrics.append(dict(dataset=ds,method=m,true_unique_sites=len(truth),predicted_unique_sites=len(pred),correct_unique_sites=len(correct),
            incorrect_unique_sites=len(pred-truth),site_precision=precision,site_recall=recall,site_f1=2*precision*recall/(precision+recall) if precision+recall>0 else 0,
            site_identity='dataset|peptide sequence|position',primary_macro_dataset=True))
        sf=pd.DataFrame([dict(dataset=ds,method=m,sequence=seq,position=p,confidence=conf,is_correct=(seq,p) in truth) for (seq,p),conf in evidence.items()])
        sc=threshold_table(sf) if len(sf) else threshold_table(pd.DataFrame(columns=['confidence','is_correct']))
        site_records.extend(sf.to_dict('records'))
        for alpha in [.01,.05]:
            row=choose_threshold(sc,alpha)
            sitecontrolled.append(dict(dataset=ds,method=m,target_site_flr=alpha,retained_unique_sites=int(row.retained) if row is not None else 0,
                correct_unique_sites=int(row.correct) if row is not None else 0,incorrect_unique_sites=int(row.incorrect) if row is not None else 0,
                site_recall=float(row.correct)/len(truth) if row is not None else 0,threshold=float(row.threshold) if row is not None else None,
                achieved_site_flr=float(row.empirical_flr) if row is not None else None,primary_macro_dataset=True))
        for label,lo,hi in [('1',1,1),('2–3',2,3),('4–10',4,10),('≥11',11,np.inf)]:
            universe={k for k,n in truth_counter.items() if lo<=n<=hi}
            supportrows.append(dict(dataset=ds,method=m,psm_support=label,true_unique_sites=len(universe),correctly_recovered_sites=len(universe&pred),
                site_recall=len(universe&pred)/len(universe) if universe else None,primary_macro_dataset=True))
    write('flr_retention_curve_data.csv',pd.concat(curves,ignore_index=True))
    write('flr_retention_threshold_summary.csv',thresholds);write('site_recovery_by_dataset.csv',sitemetrics)
    write('site_recovery_at_controlled_flr.csv',sitecontrolled);write('site_recovery_by_psm_support.csv',supportrows)
    write('site_confidence_records.parquet',site_records,'plot_data')

def stratification(features,long):
    columns=['peptide_length_bin','precursor_charge_bin','candidate_site_bin','candidate_peptidoform_bin','phosphorylation_multiplicity_bin','phosphorylation_residue_bin']
    records=[];full_coverage=[]
    f=features.set_index(['dataset','psm_id'])
    for (ds,m),g in long.groupby(['dataset','method'],sort=False):
        full=g.reset_index(drop=True);metadata=f.loc[[(ds,p) for p in full.psm_id]].reset_index(drop=True)
        for column in columns+['other_modification_names']:
            for label,index in metadata.groupby(column,sort=False).groups.items():
                z=full.loc[index]
                full_coverage.append(dict(dataset=ds,method=m,feature=column,group=label,input_psms=len(z),evaluable_psms=int(z.method_evaluable.sum()),
                    localization_coverage=z.method_evaluable.mean(),unsupported_psms=int((~z.method_supported).sum()),
                    missing_invalid_psms=int((z.method_supported&~z.method_evaluable).sum())))
        x=g[g.common_evaluable].copy();joined=f.loc[[(ds,p) for p in x.psm_id]].reset_index(drop=True)
        x=x.reset_index(drop=True);overall=x.is_correct.mean()
        for column in columns:
            for label,index in joined.groupby(column,sort=False).groups.items():
                z=x.loc[index]
                records.append(dict(dataset=ds,method=m,feature=column,group=label,psms=len(z),accuracy=z.is_correct.mean(),
                    delta_accuracy_pp=100*(z.is_correct.mean()-overall),localization_coverage=1.,tied_localization_rate=z.tie_count.gt(1).mean(),
                    low_support=len(z)<50,primary_macro_dataset=True,cohort='Nine-method common evaluable'))
    write('peptide_characteristics_stratification.csv',records)
    write('localization_missing_feature_stratification.csv',full_coverage)
    support=features.groupby(['dataset','peptide_length_bin','precursor_charge_bin']).size().reset_index(name='psms')
    write('feature_bin_support_before_accuracy.csv',support,'audits')

def errors(features,long):
    seqmap=features.set_index(['dataset','psm_id']).sequence.to_dict();records=[];random=[]
    for (ds,m),g in long.groupby(['dataset','method'],sort=False):
        wrong=g[g.method_evaluable&g.n_phospho.eq(1)&g.is_correct.eq(False)]
        for r in wrong.itertuples():
            t=sites(r.truth_sites)[0];p=sites(r.predicted_sites)[0];seq=seqmap[(ds,r.psm_id)]
            records.append(dict(dataset=ds,method=m,psm_id=r.psm_id,distance=abs(t-p),truth_residue='p'+seq[t-1],predicted_residue='p'+seq[p-1],
                prediction_tied=r.tie_count>1,primary_macro_dataset=True))
            choices=[i for i,c in enumerate(seq,1) if c in 'STY' and i!=t]
            for q in choices:random.append(dict(dataset=ds,method=m,distance=abs(t-q),weight=1/len(choices),psm_id=r.psm_id))
    error=write('localization_error_distance.csv',records)
    transition=error.groupby(['dataset','method','truth_residue','predicted_residue']).size()
    index=pd.MultiIndex.from_product([list(long.dataset.unique()),list(long.method.unique()),['pS','pT','pY'],['pS','pT','pY']],names=['dataset','method','truth_residue','predicted_residue'])
    write('residue_error_transition.csv',transition.reindex(index,fill_value=0).reset_index(name='psms'))
    max_distance=int(error.distance.max()) if len(error) else 0;ecdf=[]
    rand=pd.DataFrame(random)
    for (ds,m),g in error.groupby(['dataset','method'],sort=False):
        rr=rand[(rand.dataset==ds)&(rand.method==m)]
        hist=g.distance.value_counts().reindex(range(max_distance+1),fill_value=0).cumsum()/len(g)
        rh=rr.groupby('distance').weight.sum().reindex(range(max_distance+1),fill_value=0).cumsum()/len(g)
        for d in range(max_distance+1):ecdf.append(dict(dataset=ds,method=m,distance=d,ecdf=hist.loc[d],random_error_ecdf=rh.loc[d],error_psms=len(g),primary_macro_dataset=True))
    write('localization_error_distance_ecdf.csv',ecdf)
    # Same-error-PSM sensitivity: no inference from differing error populations.
    paired=[]
    for ds,g in error.groupby('dataset',sort=False):
        wide=g.pivot(index='psm_id',columns='method',values='distance')
        for a,b in itertools.combinations(METHODS,2):
            if a in wide and b in wide:
                z=wide[[a,b]].dropna();paired.append(dict(dataset=ds,method_a=a,method_b=b,both_wrong_psms=len(z),mean_distance_difference=(z[a]-z[b]).mean()))
    write('error_distance_same_psm_sensitivity.csv',paired)

def reproducibility(features,long):
    # Only source-confirmed technical replicate maps can enter the primary analysis.
    # Repeated scans within one RAW are computed separately as spectral consistency.
    f=features.set_index(['dataset','psm_id']);records=[]
    for (ds,m),g in long.groupby(['dataset','method'],sort=False):
        x=g.copy().set_index('psm_id');z=f.loc[[(ds,p) for p in x.index]].reset_index(drop=True)
        z['predicted_sites']=x.predicted_sites.to_numpy();z['is_correct']=x.is_correct.to_numpy()
        z['valid_unique']=(x.method_evaluable&x.tie_count.eq(1)).to_numpy()
        formrows=[]
        for key,v in z.groupby(['raw_file','sequence','truth_sites','modification_signature','charge'],sort=False):
            n=len(v)
            if n<2:continue
            usable=v[v.valid_unique];u=len(usable);total=u*(u-1)//2
            if not total:continue
            nc=int(usable.is_correct.sum());nw=u-nc
            wrong=usable[usable.is_correct.eq(False)].predicted_sites.value_counts()
            same_wrong=int(sum(k*(k-1)//2 for k in wrong))
            formrows.append(dict(raw_file=key[0],form=json.dumps(key[1:],default=str),both_correct=nc*(nc-1)//2/total,
                same_incorrect=same_wrong/total,one_correct=nc*nw/total,
                different_incorrect=(nw*(nw-1)//2-same_wrong)/total,
                comparable_pairs=total,all_pairs=n*(n-1)//2,valid_pair_fraction=total/(n*(n-1)//2)))
        if formrows:
            frames=pd.DataFrame(formrows)
            form_means=frames.groupby('form')[['both_correct','same_incorrect','one_correct','different_incorrect']].mean()
            for status in ['both_correct','same_incorrect','one_correct','different_incorrect']:
                records.append(dict(dataset=ds,method=m,status=status,fraction=form_means[status].mean(),
                    phosphopeptidoform_raw_charge_groups=len(frames),independent_phosphopeptidoform_charge_groups=len(form_means),comparable_psm_pairs=frames.comparable_pairs.sum(),
                    pair_coverage=frames.comparable_pairs.sum()/frames.all_pairs.sum(),scope='WITHIN_RAW_SPECTRAL_CONSISTENCY_NOT_TECHNICAL_REPLICATES',primary_macro_dataset=True))
    write('localization_reproducibility_within_raw.csv',records)
    write('localization_reproducibility.csv',[dict(dataset=ds,status='NA_RELIABLE_TECHNICAL_REPLICATE_DESIGN_NOT_YET_MAPPED',reason='Different RAW names alone are not proof of technical replication') for ds in features.dataset.unique()])

def score_profile(source):
    path=Path(source)/'localization_summary.tsv'
    if not path.exists():return 'NA'
    keys=set()
    with path.open() as handle:
        for i,row in enumerate(csv.DictReader(handle,delimiter='\t')):
            for key in CONF_KEYS:
                try:
                    if np.isfinite(float(row.get(key,''))):keys.add(key);break
                except (TypeError,ValueError):pass
            if i>=100:break
    return '|'.join(sorted(keys)) or 'NA'

def transferability(features,long):
    rows=[];profiles={}
    for (ds,m),g in long.groupby(['dataset','method'],sort=False):
        variants=set(g.loc[g.method_evaluable,'native_method_variant'].dropna())
        definitions={score_profile(s) for s in g.loc[g.method_evaluable,'native_prediction_source'].dropna().unique() if s}
        profiles[(ds,m)]=(variants,definitions)
    for dev in [d for d in ['PXD000138','PXD031171'] if d in set(features.dataset)]:
        for m in long.method.unique():
            g=long[(long.dataset==dev)&(long.method==m)&long.method_evaluable];curve=threshold_table(g)
            for alpha in [.01,.05]:
                chosen=choose_threshold(curve,alpha)
                for test in features.dataset.unique():
                    if dev==test:continue
                    z=long[(long.dataset==test)&(long.method==m)&long.method_evaluable]
                    compatible=profiles[(dev,m)]==profiles[(test,m)] and profiles[(dev,m)][1]!={'NA'}
                    record=dict(development_dataset=dev,test_dataset=test,method=m,target_flr=alpha,
                        selected_threshold=chosen.threshold if chosen is not None else None,
                        development_retention=chosen.retained/len(features[features.dataset==dev]) if chosen is not None else 0,
                        score_compatible=compatible,development_score_definition='|'.join(profiles[(dev,m)][1]),
                        status='EVALUATED' if compatible and chosen is not None else 'NA_INCOMPATIBLE_VARIANT_OR_SCORE' if not compatible else 'NA_NO_NONEMPTY_DEVELOPMENT_THRESHOLD',
                        peptide_sequence_overlap=len(set(features[features.dataset==dev].sequence)&set(features[features.dataset==test].sequence)),
                        external_independence_claimed=False)
                    retained=z[z.confidence>=chosen.threshold] if compatible and chosen is not None else z.iloc[:0]
                    n=len(retained);correct=int(retained.is_correct.sum())
                    record.update(retained_psms=n if compatible and chosen is not None else None,
                        correct_psms=correct if compatible and chosen is not None else None,incorrect_psms=n-correct if compatible and chosen is not None else None,
                        test_retention=n/len(features[features.dataset==test]) if compatible and chosen is not None else None,
                        achieved_test_flr=(n-correct)/n if n else None)
                    rows.append(record)
    write('confidence_threshold_transferability.csv',rows)
    write('native_threshold_evaluation.csv',[dict(method=m,status='NA_NO_VERIFIED_OFFICIAL_THRESHOLD_FOR_SELECTED_SCORE_VARIANT',
        reason='No probability interpretation or threshold copied across native score definitions') for m in long.method.unique()])

def runtime(datasets,methods):
    selected=pd.read_csv(BASE/'current_view_v2/selected_results.csv');runs=[];summary=[]
    for ds in [d for d in ['PXD000138','PXD031171'] if d in datasets]:
        for m in methods:
            lineage=json.loads((BASE/'assembled_results'/ds/m/'component_runs.json').read_text())['native_sources']
            for src in lineage:
                native=Path(src);measurement=native.parent.parent/'measurement.json';repair=native/'repair_execution.json'
                p=measurement if measurement.exists() else repair
                record=json.loads(p.read_text()) if p.exists() else {}
                runs.append(dict(dataset=ds,method=m,source=src,measurement_receipt=str(p),
                    actual_elapsed_seconds=record.get('wall_seconds',record.get('ordinary_wall_seconds')),
                    protocol=record.get('formal_timing_protocol','NOT_MEASURED'),
                    controlled_comparable=record.get('controlled_comparable_timing',False),full_cohort_measurement=False,
                    cpu_threads=record.get('requested_threads'),gpu_model=record.get('gpu_model'),number_of_repeats=1,
                    excludes_public_raw_conversion='UNVERIFIED',includes_all_reference_generation='UNVERIFIED'))
            summary.append(dict(dataset=ds,method=m,total_runtime=None,runtime_per_1000_psms=None,preparation=None,reference_generation=None,scoring=None,output=None,unresolved=None,
                runtime_status='NA_NO_COMPLETE_STABLE_COHORT_EQUAL_RESOURCE_MEASUREMENT',
                reason='Composite baseline plus delta/correction runs; component reuse or mixed resource protocols. Do not invent summed comparable timings.',number_of_repeats=1))
    write('runtime_runs.csv',runs);write('runtime_summary.csv',summary)

def report():
    aggregate_specs=[('site_recovery_by_dataset.csv',['site_precision','site_recall','site_f1'],'site_recovery_summary.csv',[]),
        ('site_recovery_at_controlled_flr.csv',['site_recall'],'site_recovery_controlled_flr_summary.csv',['target_site_flr']),
        ('peptide_characteristics_stratification.csv',['delta_accuracy_pp'],'peptide_characteristics_summary.csv',['feature','group']),
        ('site_recovery_by_psm_support.csv',['site_recall'],'psm_support_summary.csv',['psm_support']),
        ('localization_coverage_by_dataset.csv',['fraction'],'localization_coverage_summary.csv',['status'])]
    for source,metrics,target,extra in aggregate_specs:
        path=OUT/'summaries'/source
        if not path.exists():continue
        f=pd.read_csv(path)
        if 'low_support' in f:f=f[~f.low_support]
        rows=[]
        for scope,z in [('primary_all_ten_declared_variants',f),('all_ten_declared_variants',f)]:
            for key,g in z.groupby(['method']+extra,dropna=False,sort=False):
                key=(key,) if not isinstance(key,tuple) else key
                for metric in metrics:
                    v=pd.to_numeric(g[metric],errors='coerce').dropna()
                    rows.append(dict(scope=scope,**dict(zip(['method']+extra,key)),metric=metric,macro_mean=v.mean(),sd=v.std(ddof=1),
                        median=v.median(),minimum=v.min(),maximum=v.max(),valid_datasets=len(v)))
        write(target,rows)
    tasks=[('workflow','workflow.csv','plot_data'),('dataset_characteristics','dataset_scale.csv','summaries'),
        ('localization_accuracy','localization_accuracy_summary.csv','summaries'),('localization_coverage','localization_coverage_by_dataset.csv','summaries'),
        ('flr_retention','flr_retention_threshold_summary.csv','summaries'),('site_recovery','site_recovery_by_dataset.csv','summaries'),
        ('site_controlled_flr','site_recovery_at_controlled_flr.csv','summaries'),('peptide_characteristics','peptide_characteristics_stratification.csv','summaries'),
        ('psm_support','site_recovery_by_psm_support.csv','summaries'),('error_distance','localization_error_distance.csv','summaries'),
        ('reproducibility','localization_reproducibility.csv','summaries'),('threshold_transferability','confidence_threshold_transferability.csv','summaries'),('runtime','runtime_summary.csv','summaries')]
    states=[];sections=[]
    for name,file,folder in tasks:
        p=OUT/folder/file
        if not p.exists():state='NOT_RUN';count=0;content='Not yet computed.'
        else:
            x=pd.read_csv(p);count=len(x);state='COMPUTED'
            if name=='runtime':state='BLOCKED_CONTROLLED_MEASUREMENT'
            if name=='reproducibility':state='PARTIAL_WITHIN_RAW_ONLY'
            if name=='dataset_characteristics' and not (OUT/'summaries/dataset_spectral_evidence.csv').exists():state='PARTIAL_SPECTRAL_FEATURES_PENDING'
            content=x.head(15).to_html(index=False,float_format=lambda v:f'{v:.4g}')
        states.append(dict(analysis=name,status=state,rows=count,result=str(p)))
        mapping={'site_recovery':['site_recovery_metrics','correct_unique_sites'],
            'site_controlled_flr':['site_recovery_at_controlled_flr'],'psm_support':['site_recovery_by_psm_support_PXD000138','site_recovery_by_psm_support_PXD031171'],
            'error_distance':['localization_error_distance'],'reproducibility':['localization_reproducibility_within_raw'],
            'threshold_transferability':['confidence_threshold_transferability']}
        images=[OUT/'figures'/(stem+'.png') for stem in mapping[name]] if name in mapping else sorted((OUT/'figures').glob(name+'*.png'))
        artwork=''
        for q in images:
            if not q.exists():continue
            caption=OUT/'plot_data'/(q.stem+'_caption.json')
            description=json.loads(caption.read_text())['description'] if caption.exists() else ''
            artwork+=f'<figure><img src="../figures/{q.name}" style="max-width:100%"><figcaption>{html.escape(description)}</figcaption></figure>'
        sections.append(f'<h2>{html.escape(name)}</h2><p>{state}; {count} rows. Source: {html.escape(str(p))}</p>'+content+artwork)
    write('analysis_status.csv',states,'audits')
    text='''<!doctype html><html><head><meta charset="utf-8"><title>Ten-dataset Figure 1 analysis</title><style>body{font:15px Arial;color:#111;margin:36px;max-width:1500px}table{border-collapse:collapse;font-size:12px}td,th{padding:5px;border:1px solid #ddd}h2{margin-top:36px}</style></head><body><h1>Ten-dataset Figure 1 analysis</h1>
<p>All ten datasets retained, 90 method cells and 108,328 historical PSMs. Source predictions and truth are immutable references; no new training or Figure 2/3 experiments.</p>
<p>Primary paired accuracy summaries include all ten datasets for every method, as explicitly requested. PXD006722 and PXD004573 are included with their declared predictor/adapter variants; their DeepFLR isotope-intensity transfer remains exploratory and is not relabeled as a validated original-model configuration.</p>
<p>DeepMS2 includes explicit DeepDIA/pDeep2 configurations, including actual-charge 4+/5+ pDeep2 inference. These are configured pipeline results, not a uniform DeepDIA predictor benchmark. DeepRescore2 uses frozen pretrained predictors.</p>
<p>Performance artwork displays only PXD000138 and PXD031171 separately, with one observed bar per method/dataset and no error bars. Dataset distribution artwork retains all ten cohorts. Statistical tables retain the full ten-dataset analyses.</p>
<p>Primary accuracy uses common PSMs per dataset. Macro statistics weight datasets equally, SD uses ddof=1. Method-specific accuracy, full-input correct yield, complete top ties and tie expectation remain separate. Low-support strata (n&lt;50) are not silently included in aggregate heatmaps.</p>
<p>FLR thresholds are retrospective, accept entire equal-score blocks and do not guarantee error control on unknown truth. Site confidence is max supporting PSM confidence without truth selection; site identity is dataset/peptide sequence/position. No protein mapping is inferred.</p>
<p>Reproducibility of scans within a RAW is supplementary spectral consistency, not independently verified technical replication. Cross-dataset threshold transfers are evaluated only for matching predictor-variant sets and confidence field profiles, with overlap and zero retention reported.</p>
<p>Controlled full-cohort runtime plots are blocked by composite runs and unequal resource protocols. Actual receipts are preserved; no zero or summed reuse timing is called a formal measurement. Three timing repeats are not launched, respecting the user's earlier preference.</p>
<p>The requested LM20261125(3).pptx was not found in the project search; historical Figure 1 scripts and images were inspected as style references. The attachment's method order/colors are used because historical scripts contain an obsolete Prosit-PTM method and inconsistent color schemes. No panel numbers or combined Figure 1 are generated.</p>
'''
    snapshot=OUT/'audits/source_snapshot.json'
    if snapshot.exists():
        s=json.loads(snapshot.read_text());sources=s['source_files']
        text=text.replace('All ten datasets retained, 90 method cells and 108,328 historical PSMs.',
            f"This snapshot contains {len({r['dataset'] for r in sources})} datasets, {len(sources)} source method cells and {s['total_input_psms']:,} historical PSMs. All ten project datasets remain retained in the full revision.")
    validation=OUT/'audits/isotope_adapter_validation.csv'
    if validation.exists():text+='<h2>Isotope adapter validation</h2>'+pd.read_csv(validation).to_html(index=False)
    summary=OUT/'summaries/localization_accuracy_summary.csv'
    if summary.exists():text+='<h2>Observed primary accuracy summary</h2>'+pd.read_csv(summary).query("scope == 'primary_all_ten_declared_variants'").to_html(index=False,float_format=lambda v:f'{v:.4g}')
    (OUT/'reports/FIGURE1_ANALYSIS_REPORT.html').write_text(text+''.join(sections)+'</body></html>')

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',nargs='+',choices=DATASETS);parser.add_argument('--method',nargs='+',choices=METHODS)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--analysis',nargs='+',default=['all']);parser.add_argument('--force',action='store_true');parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    datasets=args.dataset or DATASETS;methods=args.method or METHODS
    if args.output:OUT=args.output.resolve()
    elif args.dataset or args.method:
        key=hashlib.sha256(json.dumps([datasets,methods]).encode()).hexdigest()[:12]
        OUT=OUT/'subsets'/key
    initialize()
    if not args.plot_only:
        # Single-method runs still use the nine-method common-cohort definition.
        inputs,long=load_snapshot(datasets,METHODS,args.force)
        long=long[long.method.isin(methods)].copy();inventory(datasets,methods)
        features=feature_frame(inputs)
        tasks={'accuracy':lambda:accuracy(long),'flr_sites':lambda:flr_and_sites(inputs,long),'stratification':lambda:stratification(features,long),
            'errors':lambda:errors(features,long),'reproducibility':lambda:reproducibility(features,long),'transferability':lambda:transferability(features,long),
            'runtime':lambda:runtime(datasets,methods)}
        for name,function in tasks.items():
            if 'all' in args.analysis or name in args.analysis:
                started=time.monotonic();print('START',name,flush=True);function();print('DONE',name,round(time.monotonic()-started,2),flush=True)
    from pipelines.localization_benchmark.ten_dataset_plots import plot_all
    plot_all();report();print('Figure 1 analysis saved:',OUT,flush=True)

if __name__=='__main__':main()
