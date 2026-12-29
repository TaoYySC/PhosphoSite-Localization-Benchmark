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

ROOT = DATA / "Figure3_Figure4_TP_Definitions"
OUT = ROOT / 'Figure3_Reconstructed'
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
from phosloc.theoretical_core import TheoreticalPeptide, fragment_ions, parse_positions, peptide_key, mass, _unique_within, _absent_from_competitor
sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.matching import match_ions
from itertools import combinations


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


def specific(nodes):
    """Exclusive coordinates at the frozen 0.02 Da theoretical separation."""
    mz = [np.array([node[0] for node in v],dtype=float) for v in nodes]
    return {(side,node) for side,values in enumerate(nodes) for node,keep in zip(values,
        _unique_within(mz[side],.02)&_absent_from_competitor(mz[side],np.sort(mz[1-side]),.02)) if keep}


def full_mask(nodes,x):
    mask=np.zeros(len(x),dtype=np.uint8)
    for side,values in enumerate(nodes):
        lo,hi=windows(x,np.sort([node[0] for node in values]))
        mask[hi>lo]|=1<<side
    return mask


def reconstruct_baseline(nodes,x,y):
    candidates=sorted(specific(nodes),key=lambda z:(z[0], z[1][1],z[1][2]))
    coords=np.array([node[0] for _,node in candidates])
    tic=y.sum()
    result=[]
    for hit in match_ions(coords,x,.02):
        peak=hit.peak_index
        side,(mz,cut,token)=candidates[hit.ion_index]
        if hit.ambiguity!='unique' or any(s!=side and abs(z[0]-x[peak])<=.02 for s,z in candidates):
            continue
        result.append((peak,side,cut,(x[peak]-mz)/mz*1e6,100*y[peak]/tic,token))
    return result


def evidence_statistics(edges):
    positions=[{},{}]
    for peak,side,cut,ppm,pct,token in edges:
        if abs(ppm)<=10 and pct>=.1:
            positions[side][cut]=max(pct,positions[side].get(cut,0))
    return [sum(p.values()) for p in positions],[len(p) for p in positions]


def main():
    directory=DATA / 'Figure3_Figure4_TP_Definitions/Figure3_Reconstructed/scripts/data'/('shard%d'%extras.shard()[0] if extras.shard() else '')
    directory.mkdir(parents=True,exist_ok=True)
    cohort=pd.read_parquet(ROOT/'Figure3_Updated/source_data/cohort_audit.parquet').set_index('psm_id',drop=False)
    groups_list=extras.shard_groups(cohort)
    shard_ids=[pid for _,g in groups_list for pid in g.index]
    pairs=pd.read_parquet(F2/'figure2_def/D3_directional_pairs.parquet')
    pairs=pairs[pairs.psm_id.isin(shard_ids)]
    raw_predictions=extras.read_pred(shard_ids)
    pred_groups={pid:g for pid,g in raw_predictions.groupby('psm_id',sort=False)}
    assert set(shard_ids)<=set(pred_groups)
    theory=extras.read_theory(shard_ids)
    theory_groups={pid:g for pid,g in theory.groupby('psm_id',sort=False)}
    ledger=extras.read_ledger(shard_ids).merge(pairs[INDEX],on=INDEX,validate='m:1')
    by_pair={key:g for key,g in ledger.groupby(INDEX,sort=False)}
    by_psm={pid:g for pid,g in pairs.groupby('psm_id',sort=False)}
    frozen=pd.read_parquet(F2/'figure2_def/reliable_direction/heldout_candidate_pairs.parquet').set_index(INDEX)
    family_of={}
    for dataset,(path,column) in FAMILIES.items():
        table=pd.read_csv(RES/dataset/path,sep='\t',usecols=['psm_id',column],dtype=str).drop_duplicates()
        family_of.update(table[table.psm_id.isin(shard_ids)].set_index('psm_id')[column].to_dict())
    assert set(family_of)==set(shard_ids)
    rows,edges,competing,graph,examples = [],[],[],[],[]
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
            archived = {tuple(sorted((int(p.truth),int(p.alternative)))): p for p in by_psm[pid].itertuples()}
            for pair_key in combinations(sorted(sites),2):
                pair = archived.get(pair_key)
                truth, alt = (int(pair.truth),int(pair.alternative)) if pair is not None else pair_key
                pair_id = pair.isomer_pair_id if pair is not None else f'extra:{truth}:{alt}'
                base_nodes = [base_by_site[truth],base_by_site[alt]]
                if pair is not None:
                    data=by_pair.get((pid,pair_id))
                    bas=[]
                    if data is not None:
                        for p in data.itertuples():
                            idx=p.experimental_peak_index
                            assert abs(x[idx]-p.observed_mz)<1e-8 and np.isclose(y[idx],p.matched_intensity,rtol=1e-12)
                            bas.append((idx,int(int(p.phosphate_positions)!=truth),p.cleavage_position,p.mass_error_ppm,
                                        100*y[idx]/y.sum(),f'{p.ion_series}{p.ion_number}^{p.ion_charge}'))
                    ref=frozen.loc[pid,pair_id]
                    state, stricter, a,b=scores(bas)
                    assert bool(state>=2)==bool(ref.confident_vote) and (state!=2 or ref.winner_true) and (state!=3 or not ref.winner_true)
                    assert np.isclose(a,ref.winner_intensity if ref.winner_true else ref.loser_intensity,rtol=1e-11)
                    assert np.isclose(b,ref.loser_intensity if ref.winner_true else ref.winner_intensity,rtol=1e-11)
                else:
                    bas = reconstruct_baseline(base_nodes,x,y)
                original = {row[0]:row for row in bas}
                tic = y.sum()
                if pair is not None:
                    base_coords = specific(base_nodes)
                    base_cuts = {(side,node[1]) for side,node in base_coords}
                    baseline_mask = full_mask(base_nodes,x)
                for code in ('Baseline','T','P','TP'):
                    nodes=[sorted(set((additions[site] if 'T' in code else [])+(pred_by_site[site] if 'P' in code else []))) for site in (truth,alt)]
                    current,new,distinct,new_physical=compare(bas,nodes,x,y,*base_nodes,0)
                    all_nodes=[sorted(set(b+n)) for b,n in zip(base_nodes,nodes)]
                    state,strict,a,b=scores(current)
                    graph.append((dataset,pid,pair_id,code,truth,alt,state,pair is not None))
                    if pair is None:
                        continue
                    coords = specific(all_nodes)
                    curr = {row[0]:row for row in current}
                    assert len(curr) == len(current)
                    new_cuts = {(r[1],r[2]) for r in current}
                    matches = [{(node[1],node[2]):node for s,node in coords if s==side} for side in (0,1)]
                    fixed_matches = [{(node[1],node[2]):node for s,node in base_coords if s==side} for side in (0,1)]
                    matched = set()
                    fixed = set()
                    for peak,side,cut,ppm,pct,token in current:
                        mass_value = x[peak]/(1+ppm*1e-6)
                        for lookup,collection in ((matches,matched),(fixed_matches,fixed)):
                            node=lookup[side].get((cut,token))
                            if node is not None and abs(node[0]-mass_value)<.0001:
                                collection.add((side,node))
                    totals, cuts = evidence_statistics(current)
                    ntotals,ncuts = evidence_statistics(new)
                    new_state = scores(new)[0]
                    lost=set(original)-set(curr)
                    gained=set(curr)-set(original)
                    changed={pk for pk in set(curr)&set(original) if curr[pk][1:3]!=original[pk][1:3] or curr[pk][-1]!=original[pk][-1]}
                    rows.append((dataset,pid,pair_id,code,truth,alt,family_of[pid],int(ref.fold),state,strict,len(coords),len(coords-base_coords),len(base_coords-coords),len(curr),len(gained),len(lost),len(changed),sum(baseline_mask[k]==0 for k in gained),sum(baseline_mask[k]!=0 for k in gained),len(new_cuts),len(new_cuts-{(r[1],r[2]) for r in bas}),len({(s,n[1]) for s,n in coords}),len(matched),len(fixed),len({(s,n[1]) for s,n in matched}),len({(s,n[1]) for s,n in fixed}),a,b,*cuts,*ntotals,*ncuts,new_state,distinct))
                    for pk in sorted(set(original)|set(curr)):
                        old=original.get(pk); post=curr.get(pk)
                        edges.append((dataset,pid,pair_id,code,pk,x[pk],100*y[pk]/tic,int(baseline_mask[pk]),*(old[1:4]+old[5:] if old else (None,)*4),*(post[1:4]+post[5:] if post else (None,)*4)))
                        if pk in lost:
                            for side,options in enumerate(all_nodes):
                                for coord,cut,token in options:
                                    if abs(coord-x[pk])<=.02:
                                        competing.append((dataset,pid,pair_id,code,pk,side,cut,token,coord,(x[pk]-coord)/coord*1e6,
                                            (coord,cut,token) in nodes[side]))
                    baseline_state = scores(bas)[0]
                    if code != 'Baseline' and baseline_state != 2 and state==2 and new or code=='TP' and lost:
                        slot = (dataset,code,'gain' if state==2 and baseline_state!=2 else 'loss')
                        if slot[-1]=='gain' and sum(q[0]==slot for q in examples)<50 or pid.endswith('15.raw:scan=3168:msfragger_primary') or code=='TP' and lost and sum(q[0]==slot for q in examples)<100:
                            examples.append((slot,pid,pair_id,x.tolist(),(100*y/tic).tolist()))
        print(dataset,raw,len(group),flush=True)
    fieldsets = {
      'pair_metrics': (rows,'dataset psm_id isomer_pair_id strategy candidate_0 candidate_1 family fold state strict theoretical theoretical_gained theoretical_lost observed peak_gained peak_lost peak_reassigned gained_unmatched gained_previously_matched observed_side_cleavages newly_supported_side_cleavages theoretical_side_cleavages matched_theoretical matched_fixed matched_cleavages matched_fixed_cleavages true_intensity alt_intensity true_cuts alt_cuts new_true_intensity new_alt_intensity new_true_cuts new_alt_cuts new_state distinguishable'),
      'assignment_trace': (edges,'dataset psm_id isomer_pair_id strategy peak_id experimental_mz TIC_percent baseline_match_mask baseline_side baseline_cleavage baseline_ppm baseline_ion side cleavage ppm ion'),
      'competing_assignments': (competing,'dataset psm_id isomer_pair_id strategy peak_id side cleavage ion theoretical_mz ppm added_coordinate'),
      'full_candidate_graph': (graph,'dataset psm_id isomer_pair_id strategy candidate_0 candidate_1 state frozen_truth_pair'),
      'spectra': (examples,'slot psm_id isomer_pair_id mz TIC_percent'),
    }
    for name,(data,columns) in fieldsets.items():
        if name=='spectra':
            data=[(*slot,pid,pair,mz,yy) for slot,pid,pair,mz,yy in examples]
            columns='dataset strategy example_kind psm_id isomer_pair_id mz TIC_percent'
        pd.DataFrame(data,columns=columns.split()).to_parquet(directory/f'{name}.parquet',index=False)

if __name__=='__main__':
    main()
