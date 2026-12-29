"""Replay Figure 3 fragment additions against the finalized Figure 2 ledger."""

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
import json
import re
import sys

import numpy as np
import pandas as pd

OUT = DATA / "Figure3_Figure4_TP_Definitions/Figure3_Updated"
ROOT = DATA / "Figure3_Figure4_TP_Definitions"
RES = ROOT / 'results'
MAIN = RES / 'manuscript_figures/main'
F2 = RES / 'pairwise_diagnostic_information_v1'
STAGE = RES / 'shared_failure_analysis'
PRED = MAIN / 'Figure3B_Independent_Predicted_Spectrum_Information/v20261214_formal/evidence_exports'
OLD = ROOT / 'inputs/cohort.parquet'
FAMILIES = {'PXD000138': ('formal/unified_search/benchmark/split_manifest.tsv', 'synthetic_family_component'),
            'PXD031171': ('formal/splits/split_manifest.tsv','component_id')}
STRATEGIES = ['Baseline','T','P','E','TP','TE','PE','TPE']
CONTROLS = (-10., -5., 5., 10.)
INDEX = ['psm_id','isomer_pair_id']
import pipelines.evidence_recovery.recovery_inputs as extras
sys.path.insert(0, str(CODE / 'src/phosloc'))
from phosloc.theoretical_core import TheoreticalPeptide, fragment_ions, parse_positions, peptide_key, mass


def windows(x, targets, tol=.02):
    return targets.searchsorted(x-tol), targets.searchsorted(x+tol, side='right')


def scores(edges):
    cleavage = [{}, {}]
    for peak, side, cut, error, pct, token in edges:
        if abs(error) <= 10 and pct >= .1:
            cleavage[side][cut] = max(pct, cleavage[side].get(cut, 0))
    a, b = [sum(item.values()) for item in cleavage]
    winner = int(b > a)
    top, other = max(a,b), min(a,b)
    original = top > other and len(cleavage[winner]) >= 2 and top >= 2*other
    stricter = original and top >= 3*other and top-other >= 1
    return (0 if not edges else (2+winner if original else 1), stricter, a, b)


def compare(base, additions, raw_mz, intensity, true_ions, candidate_ions, shift):
    masses = [np.array(sorted([node[0] for node in ions])) for ions in (true_ions, candidate_ions)]
    masks = np.zeros(len(raw_mz),dtype=np.uint8)
    for side, coords in enumerate(masses):
        lo,hi = windows(raw_mz,coords)
        masks[hi>lo] |= 1<<side
    baseline_mask = masks.copy()
    matches = [{}, {}]
    tic = intensity.sum()
    for side, ions in enumerate(additions):
        for coordinate, cut, token in ions:
            target = coordinate + shift
            lo,hi = np.searchsorted(raw_mz, [target-.02, target+.02])
            hi = raw_mz.searchsorted(target+.02,side='right')
            for peak in range(lo,hi):
                masks[peak] |= 1<<side
                error = raw_mz[peak]-target
                matches[side].setdefault(peak, []).append((abs(error),cut,token,error/target*1e6))
    accepted = [r for r in base if masks[r[0]] != 3 or baseline_mask[r[0]] == 3 and not matches[1-r[1]].get(r[0])]
    used = {r[0] for r in base}
    # Deduplicate physical peaks and ion assignments, and keep the nearest candidate-specific edge.
    proposed = []
    for side, hit in enumerate(matches):
        for peak, choices in hit.items():
            if peak in used or masks[peak] != (1<<side):
                continue
            choices.sort()
            if len(choices)>1 and abs(choices[0][0]-choices[1][0]) < 1e-12 and choices[0][1]!=choices[1][1]:
                continue
            err, cut, token, ppm = choices[0]
            proposed.append((err, peak, side, cut, ppm, token))
    added = []
    claimed = set()
    for _,peak,side,cut,ppm,token in sorted(proposed):
        if peak in used or (side,token) in claimed:
            continue
        used.add(peak)
        claimed.add((side,token))
        added.append((peak,side,cut,ppm,float(100*intensity[peak]/tic),token))
    return accepted + added, added, bool(np.any((masks==1)|(masks==2))), int(((baseline_mask==0)&(masks>0)).sum())


def load_mgf(dataset, raw, scans):
    run = Path(raw).stem
    f = RES / dataset / 'formal'
    index_path=f/'sdi/data/mgf_index'/f'{run}.parquet'
    file=f/'spectra'/run/f'{run}.mgf'
    stamp=json.loads(index_path.with_suffix('.json').read_text())
    assert file.stat().st_size == stamp['size'] and file.stat().st_mtime_ns == stamp['mtime_ns']
    index=pd.read_parquet(index_path,columns=['scan_number','offset','end_offset']).set_index('scan_number')
    with file.open('rb') as handle:
        for scan in scans:
            row=index.loc[scan]
            handle.seek(int(row.offset))
            lines=handle.read(int(row.end_offset-row.offset)).decode().splitlines()
            assert f'SCANS={scan}' in lines
            xy=np.array([tuple(map(float,line.split()[:2])) for line in lines if line and line[0] in '0123456789+-.'])
            xy=xy[np.isfinite(xy).all(axis=1)&(xy>0).all(axis=1)]
            x,ids=np.unique(xy[:,0],return_inverse=True)
            y=np.zeros(len(x))
            np.add.at(y,ids,xy[:,1])
            yield scan,x,y


def main():
    directory=OUT/'source_data'
    S = extras.suffix()
    primary = extras.shard() is None or extras.shard()[0] == 0
    stage3=pd.read_csv(STAGE/'03_theoretical_features/theoretical_psm_features.tsv',sep='\t',low_memory=False)
    stage4=pd.read_csv(STAGE/'04_spectral_evidence/full/experimental_psm_features.tsv',sep='\t',low_memory=False)
    old=pd.read_parquet(OLD)
    cohort=old.merge(stage3,on=['dataset','psm_id'],suffixes=('_legacy',''),validate='1:1')
    for column in ['peptide_sequence','candidate_sites','spectrum_id']:
        assert cohort[column].eq(cohort[column+'_legacy']).all(),column
    cohort=cohort.merge(stage4[['psm_id','raw_file','scan_number','eligible_peak_count','eligible_peak_total_intensity']],on='psm_id',validate='1:1')
    pairs=pd.read_parquet(F2/'figure2_def/D3_directional_pairs.parquet')
    errors=pd.read_csv(F2/'figure2_ef/F_error_pairs_classified.tsv.gz',sep='\t')
    if primary: errors.to_parquet(directory/'figure2_method_errors.parquet',index=False)
    pairs=pairs[pairs.psm_id.isin(cohort.psm_id)].copy()
    all_errors=errors.merge(pairs[['dataset',*INDEX]],on=['dataset',*INDEX],how='inner',validate='m:1')
    if primary:
        all_errors.to_parquet(directory/'evaluated_method_errors.parquet',index=False)
        cohort.to_parquet(directory/'cohort_audit.parquet',index=False)
    cohort.set_index('psm_id',drop=False,inplace=True)
    family={}
    for dataset,(path,column) in FAMILIES.items():
        rows=pd.read_csv(RES/dataset/path,sep='\t',usecols=['psm_id',column],dtype=str).drop_duplicates()
        selected=rows[rows.psm_id.isin(cohort.index)].set_index('psm_id',verify_integrity=True)
        family.update(selected[column].to_dict())
    assert set(family)==set(cohort.index)
    groups_list=extras.shard_groups(cohort)
    shard_ids=[pid for _,g in groups_list for pid in g.index]
    raw_predictions=extras.read_pred(shard_ids)
    pred_groups={pid:g for pid,g in raw_predictions.groupby('psm_id',sort=False)}
    assert set(shard_ids)<=set(pred_groups)
    theory=extras.read_theory(shard_ids)
    theory_groups={pid:g for pid,g in theory.groupby('psm_id',sort=False)}
    legacy_peak_dir=MAIN/'Figure3C_Independent_Experimental_Evidence_Recovery/v20261214_formal/evidence_exports/peaks'
    legacy_peaks=pd.read_parquet(legacy_peak_dir,columns=['psm_id','mz','intensity','depth'],filters=[('psm_id','in',shard_ids)])
    legacy_peak_groups={pid:g for pid,g in legacy_peaks.groupby('psm_id',sort=False)}
    assertions=[]
    ledger=extras.read_ledger(cohort.index).merge(pairs[INDEX],on=INDEX,validate='m:1')
    by_pair={key:g for key,g in ledger.groupby(INDEX,sort=False)}
    by_psm={pid:g for pid,g in pairs.groupby('psm_id',sort=False)}
    frozen=pd.read_parquet(F2/'figure2_def/reliable_direction/heldout_candidate_pairs.parquet').set_index(INDEX)
    rows=[]
    edges=[]
    shifts=[]
    examples=[]
    for (dataset,raw),group in groups_list:
        scans={int(r.scan_number):r.Index for r in group.itertuples()}
        assert len(scans)==len(group)
        for scan,x,y in load_mgf(dataset,raw,scans):
            pid=scans[scan]
            entry=cohort.loc[pid]
            sites=parse_positions(entry.candidate_sites)
            mods=tuple((int(m['position']),float(m['delta_mass']),m['name']) for m in json.loads(entry.other_modifications))
            pep=TheoreticalPeptide(entry.peptide_sequence,sites,int(entry.phosphate_count),int(entry.precursor_charge),entry.fragmentation_mode,mods)
            assert peptide_key(pep)==entry.theoretical_peptide_key and pep.phosphate_count==1
            assert len(x)==entry.eligible_peak_count and np.isclose(y.sum(),entry.eligible_peak_total_intensity,rtol=1e-12)
            legacy=legacy_peak_groups.get(pid)
            if legacy is not None:
                legacy_x=legacy.mz.to_numpy()
                legacy_y=legacy.intensity.to_numpy()
                positive=(legacy_x>0)&(legacy_y>0)
                loc=x.searchsorted(legacy_x[positive])
                present=(loc<len(x)) & np.isclose(x[np.minimum(loc,len(x)-1)],legacy_x[positive],atol=1e-7,rtol=0)
                assertions.append((dataset,pid,int(positive.sum()),int((~present).sum()),int((~legacy.depth.to_numpy()[positive]&present).sum())))
            base_by_site={}
            additions={site:[] for site in sites}
            for site in sites:
                base_by_site[site]=[]
                for ion in fragment_ions(pep,(site,)):
                    token=f"{ion['ion_series']}{ion['ion_number']}^{ion['fragment_charge']}"
                    base_by_site[site].append((ion['theoretical_mz'],ion['cleavage_position'],token))
            for fragment in theory_groups[pid].itertuples():
                if fragment.series in ('b','y') and fragment.charge <= min(2,pep.precursor_charge) and not str(fragment.loss).strip() in ('H3PO4','H2O','NH3'):
                    continue
                match=re.fullmatch(r'[aby](\d+)\^\d+(?::.*)?',fragment.fragment_id)
                assert match,fragment.fragment_id
                cut=int(match[1]) if fragment.series!='y' else len(pep.sequence)-int(match[1])
                if 0<cut<len(pep.sequence):
                    additions[int(fragment.candidate_id)].append((fragment.mz,cut,fragment.fragment_id))
            pred_by_site=extras.pred_by_site(pred_groups[pid], sites, entry.candidate_sites)
            for pair in by_psm[pid].itertuples():
                truth,alt=int(pair.truth),int(pair.alternative)
                assert truth==int(entry.true_position) and alt in sites
                data=by_pair.get((pid,pair.isomer_pair_id))
                bas=[]
                if data is not None:
                    for p in data.itertuples():
                        idx=p.experimental_peak_index
                        assert abs(x[idx]-p.observed_mz)<1e-8 and np.isclose(y[idx],p.matched_intensity,rtol=1e-12)
                        bas.append((idx,int(int(p.phosphate_positions)!=truth),p.cleavage_position,p.mass_error_ppm,
                                    100*y[idx]/y.sum(),f'{p.ion_series}{p.ion_number}^{p.ion_charge}'))
                state, stricter, a,b=scores(bas)
                ref=frozen.loc[pid,pair.isomer_pair_id]
                assert bool(state>=2)==bool(ref.confident_vote) and (state!=2 or ref.winner_true) and (state!=3 or not ref.winner_true)
                assert np.isclose(a,ref.winner_intensity if ref.winner_true else ref.loser_intensity,rtol=1e-11)
                assert np.isclose(b,ref.loser_intensity if ref.winner_true else ref.winner_intensity,rtol=1e-11)
                results={}
                original_distinct={(r[1],r[2]) for r in bas}
                for code in ('Baseline','T','P','TP'):
                    nodes=[list(set((additions[site] if 'T' in code else [])+(pred_by_site[site] if 'P' in code else []))) for site in (truth,alt)]
                    current,new,distinct,new_physical=compare(bas,nodes,x,y,base_by_site[truth],base_by_site[alt],0)
                    results[code]=(scores(current),distinct,new_physical,len(new),len({(r[1],r[2]) for r in current}-original_distinct))
                    for idx,side,cut,ppm,pct,token in (bas if code=='Baseline' else new):
                        edges.append((dataset,pid,pair.isomer_pair_id,code,idx,side,cut,ppm,pct,token,x[idx]))
                    if code in ('T','P','TP'):
                        for offset in CONTROLS:
                            shifted, added, discr, _=compare(bas,nodes,x,y,base_by_site[truth],base_by_site[alt],offset)
                            shifts.append((dataset,pid,pair.isomer_pair_id,code,offset,len(added),scores(shifted)[0]))
                    if code!='Baseline' and results[code][0][0]==2 and state!=2 and new and sum(e[0]==dataset and e[3]==code for e in examples)<5:
                        examples.append((dataset,pid,pair.isomer_pair_id,code,x.tolist(),(100*y/y.max()).tolist(),[(int(z[0]),int(z[1]),str(z[-1])) for z in new]))
                for code in STRATEGIES:
                    active=code.replace('E','') if code!='Baseline' else code
                    (st,strict,_,_),dist,phy,sd,newcuts=results[active or 'Baseline']
                    rows.append((dataset,pid,pair.isomer_pair_id,family[pid],int(ref.fold),code,state,st,strict,results['Baseline'][1],dist,phy,sd,newcuts))
        print(dataset,raw,len(group),flush=True)
    schema=['dataset',*INDEX,'family','fold','strategy','baseline_state','state','strict_called','baseline_distinguishable','distinguishable','newly_matched_physical_peaks','new_sd_peak_assignments','new_side_cleavages']
    frame=pd.DataFrame(rows,columns=schema)
    check=all_errors.merge(frame.loc[frame.strategy.eq('Baseline'),['dataset',*INDEX,'state']],on=['dataset',*INDEX],validate='m:1')
    names=['No observed SDIs','Insufficient or ambiguous','True-supported','Alternative-supported']
    assert check.category.eq(check.state.map(dict(enumerate(names)))).all()
    frame.to_parquet(directory/f'paired_states{S}.parquet',index=False)
    pd.DataFrame(edges,columns=['dataset',*INDEX,'strategy','peak_id','side','cleavage','ppm','TIC_percent','ion','mz']).to_parquet(directory/f'peak_evidence{S}.parquet',index=False)
    pd.DataFrame(shifts,columns=['dataset',*INDEX,'strategy','shift_da','new_sd_peak_assignments','state']).to_parquet(directory/f'shift_controls{S}.parquet',index=False)
    pd.DataFrame(assertions,columns=['dataset','psm_id','legacy_positive_peaks','legacy_peaks_absent_from_original','off_depth_already_present']).to_csv(OUT/f'tables/peak_audit{S}.tsv',sep='\t',index=False)
    pd.DataFrame(examples,columns=['dataset',*INDEX,'strategy','mz','intensity','new_assignments']).to_json(directory/f'candidate_spectra{S}.json',orient='records')


if __name__=='__main__':
    main()
