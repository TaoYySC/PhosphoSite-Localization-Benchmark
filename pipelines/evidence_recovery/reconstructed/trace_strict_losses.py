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
    directory=DATA / 'Figure3_Figure4_TP_Definitions/Figure3_Reconstructed/scripts/data'
    outdir=directory/('shard%d'%extras.shard()[0] if extras.shard() else '')
    outdir.mkdir(parents=True,exist_ok=True)
    assignments=pd.read_parquet(directory/'assignment_trace.parquet')
    assignments=assignments.loc[assignments.ion.notna()]
    states=pd.read_parquet(ROOT/'Figure3_Updated/source_data/paired_states.parquet')
    idx=['dataset','psm_id','isomer_pair_id']
    wide=states.loc[states.strategy.isin(['Baseline','T','P','TP'])].pivot(index=idx,columns='strategy',values='state')
    lost=wide.loc[(wide.Baseline.ne(2)) & (wide['T'].eq(2)|wide.P.eq(2)) & wide.TP.ne(2)]
    selected=assignments.merge(lost.reset_index()[idx],on=idx).groupby([*idx,'strategy']).peak_id.agg(set).to_dict()
    truth_positions=pd.read_parquet(directory/'pair_metrics.parquet').query('strategy=="Baseline"').merge(lost.reset_index(),on=idx)
    cohort=pd.read_parquet(ROOT/'Figure3_Updated/source_data/cohort_audit.parquet').set_index('psm_id',drop=False)
    cohort=cohort.loc[truth_positions.psm_id.unique()]
    groups_list=extras.shard_groups(cohort)
    shard_ids=[pid for _,g in groups_list for pid in g.index]
    raw_predictions=extras.read_pred(shard_ids)
    pred_groups={pid:g for pid,g in raw_predictions.groupby('psm_id',sort=False)}
    assert set(shard_ids)<=set(pred_groups)
    theory=extras.read_theory(shard_ids)
    theory_groups={pid:g for pid,g in theory.groupby('psm_id',sort=False)}
    by_psm={pid:g for pid,g in truth_positions.groupby('psm_id',sort=False)}
    result=[]
    spectra=[]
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
            for row in by_psm[pid].itertuples():
                key=(dataset,pid,row.isomer_pair_id)
                tp=selected.get((*key,'TP'),set())
                spectra.append((dataset,'TP','loss',pid,row.isomer_pair_id,x.tolist(),(100*y/y.sum()).tolist()))
                for strategy in ['T','P']:
                    if getattr(row,strategy)!=2: continue
                    dropped=selected.get((*key,strategy),set())-tp
                    for peak in dropped:
                        for side,site in enumerate([row.candidate_0,row.candidate_1]):
                            pre=set(base_by_site[site]+(additions[site] if strategy=='T' else pred_by_site[site]))
                            expanded=set(base_by_site[site]+additions[site]+pred_by_site[site])
                            for coordinate,cut,ion in sorted(expanded):
                                if abs(coordinate-x[peak])<=.02:
                                    result.append((*key,strategy,peak,side,cut,ion,coordinate,(x[peak]-coordinate)/coordinate*1e6,(coordinate,cut,ion) not in pre))
    pd.DataFrame(result,columns='dataset psm_id isomer_pair_id single_strategy peak_id side cleavage ion theoretical_mz ppm added_coordinate'.split()).to_parquet(outdir/'integration_peak_competition.parquet',index=False)

    pd.DataFrame(spectra,columns='dataset strategy example_kind psm_id isomer_pair_id mz TIC_percent'.split()).to_parquet(outdir/'loss_spectra.parquet',index=False)

if __name__=='__main__': main()
