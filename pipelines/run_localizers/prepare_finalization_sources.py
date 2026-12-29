#!/usr/bin/env python3
"""Freeze source-derived chemistry and corrected metadata; never infer truth from hits."""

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
from collections import defaultdict, Counter
from pathlib import Path
from lxml import etree as E
from pyteomics.mass import std_aa_mass
from pipelines.run_localizers.verification_common import ROOT, read_tsv, save, js, freeze_for, package, digest
from pipelines.run_localizers.recover_source_chains import OUT as REC

OUT=ROOT/"results/nine_method_benchmark/finalization_v1"
MASS={"Oxidation":15.994915,"Carbamidomethyl":57.021464,
      "Label:13C(6)15N(2)":8.014199,"Label:13C(6)15N(4)":10.008269}
RES={"Oxidation":"M","Carbamidomethyl":"C","Label:13C(6)15N(2)":"K","Label:13C(6)15N(4)":"R"}

def source_mods(seq,hit):
    result=[];phosphates=0
    for m in hit.findall('.//{*}mod_aminoacid_mass'):
        pos=int(m.get("position"));res=seq[pos-1];delta=float(m.get("mass"))-std_aa_mass[res]
        if res in "STY" and abs(delta-79.966331)<.02:
            phosphates+=1;continue
        matches=[name for name,mass in MASS.items() if RES[name]==res and abs(delta-mass)<.02]
        if len(matches)!=1:raise ValueError(f"unknown source chemical delta {pos} {res} {delta}")
        result.append(dict(position=pos,residue=res,name=matches[0],mass_delta=MASS[matches[0]]))
    for m in hit.findall('.//{*}modification_info'):
        if m.get("mod_nterm_mass") or m.get("mod_cterm_mass"):
            raise ValueError("terminal chemistry requires explicit adapter")
    return sorted(result,key=lambda m:m['position']),phosphates

def prepare_13210():
    ds="PXD013210";here=OUT/ds;run="TTB20160722_ISBHJOMXX001872_r01"
    original=ROOT/f"tools/synthetic_dda_mapping_validation/resolution_round4/originals/{ds}/xtandem/{run}.pep.xml"
    psms=read_tsv(REC/ds/"proposed_input_v2.tsv")
    wanted={(p['native_scan'],p['charge'],p['peptide_sequence']) for p in psms}
    hits=defaultdict(list)
    for _,e in E.iterparse(str(original),events=("end",),tag="{*}spectrum_query"):
        for h in e.findall('.//{*}search_hit'):
            key=e.get('start_scan'),e.get('assumed_charge'),h.get('peptide')
            if key not in wanted:continue
            try:
                mods,n=source_mods(key[2],h)
                hits[key].append(dict(mods=mods,n_phospho=n,query=dict(e.attrib),hit_rank=h.get('hit_rank'),
                    source_confidence=[dict(v.attrib) for v in h.findall('.//{*}peptideprophet_result')]))
            except ValueError as err:hits[key].append(dict(error=str(err)))
        e.clear()
    canonical=[];audit=[];candidates=[]
    for p in psms:
        choices=hits[p['native_scan'],p['charge'],p['peptide_sequence']]
        valid=[h for h in choices if 'error' not in h and h['n_phospho']==1]
        signatures={json.dumps(h['mods'],sort_keys=True) for h in valid}
        if len(signatures)!=1:
            audit.append(dict(psm_id=p['psm_id'],status='SOURCE_CHEMISTRY_UNRESOLVED',evidence=json.dumps(choices)))
            continue
        mods=json.loads(next(iter(signatures)))
        seq=p['peptide_sequence'];z=int(p['charge'])
        neutral=sum(std_aa_mass[c] for c in seq)+18.010564684+79.966331+sum(m['mass_delta'] for m in mods)
        theoretical=neutral/z+1.00727646677
        ppm=(float(p['precursor_mz'])/theoretical-1)*1e6
        r=dict(p,dataset=ds,benchmark_psm_id=p['psm_id'],n_phospho=1,
            other_modifications=json.dumps(mods,separators=(',',':')),
            oxidation_sites=';'.join(str(m['position']) for m in mods if m['name']=='Oxidation'),
            candidate_combination_count=p['candidate_count'],candidate_site_count=p['candidate_count'],
            fragmentation='HCD',input_version='finalization_v1_source_chemistry_spectra_v2')
        canonical.append(r)
        audit.append(dict(psm_id=p['psm_id'],status='SOURCE_CHEMISTRY_EXPLICIT',source=str(original),
            measured_mz=p['precursor_mz'],theoretical_mz=theoretical,precursor_error_ppm=ppm,
            mass_consistent=abs(ppm)<=20,evidence=json.dumps(valid),signature=r['other_modifications']))
        for s in p['candidate_sites'].split(';'):
            candidates.append(dict(candidate_id=p['psm_id']+'|sites='+s,psm_id=p['psm_id'],spectrum_id=p['spectrum_id'],
                peptide_sequence=seq,charge=z,candidate_sites=s,n_phospho=1,other_modifications=r['other_modifications']))
    save(here/'inputs/benchmark_psm.tsv',canonical)
    save(here/'inputs/common/psm_manifest.tsv',canonical)
    save(here/'inputs/common/candidate_manifest.tsv',candidates)
    save(here/'source_chemistry_audit.tsv',audit)
    asset=read_tsv(package(ds)/'common/run_assets.tsv')[0]
    asset.update(mgf_path=str(REC/ds/f'spectra_v2/{run}.mgf'),mgf_available=True,
        indexed_mzml_path=str(REC/ds/f'verified_source/{run}.mzML'))
    save(here/'inputs/common/run_assets.tsv',[asset])
    js(here/'inputs/input_manifest.json',dict(dataset=ds,psms=len(canonical),candidate_rows=len(candidates),
        original_frozen_psms=len(psms),source_pepxml_sha256=digest(original),
        source_integrity_receipt=str(REC/ds/'source_integrity.json'),
        old_new_spectrum_comparison=str(REC/ds/'conversion_comparison.json'),
        identification_quality='original source scores preserved; no invented q-value',
        physical_mass_consistent=sum(r.get('mass_consistent',False) for r in audit),historical_inputs_modified=False))
    print(ds,len(canonical),'explicit chemistry; mass-consistent',sum(r.get('mass_consistent',False) for r in audit),flush=True)

def prepare_4573():
    ds='PXD004573';here=OUT/ds
    frozen={p['psm_id']:p for p in read_tsv(freeze_for(ds))}
    oldmanifest={p['spectrum_id']:p for p in read_tsv(package(ds)/'common/psm_manifest.tsv')}
    rows=[];candidates=[]
    for t in read_tsv(REC/ds/'truth_recovered.tsv'):
        if t['truth_status']!='VERIFIED':continue
        p=frozen[t['psm_id']];chain=json.loads(t['source_provenance'].splitlines()[0]);mods=[]
        for position,delta in chain['observed_nonphospho_mods']:
            residue=p['peptide_sequence'][position-1]
            matches=[name for name,mass in MASS.items() if RES[name]==residue and abs(delta-mass)<.02]
            assert len(matches)==1
            mods.append(dict(position=position,residue=residue,name=matches[0],mass_delta=MASS[matches[0]]))
        header=chain['actual_header'];mz=header['precursor']['mz']
        r=dict(p,**{k:v for k,v in oldmanifest[p['spectrum_id']].items() if k not in p})
        r.update(dataset=ds,benchmark_psm_id=p['psm_id'],n_phospho=1,
            precursor_mz=mz,retention_time_min=float(header['retentionTime'][2:-1])/60,
            other_modifications=json.dumps(mods,separators=(',',':')),
            candidate_combination_count=p['candidate_count'],fragmentation='HCD',
            oxidation_sites=';'.join(str(m['position']) for m in mods if m['name']=='Oxidation'))
        rows.append(r)
        for s in p['candidate_sites'].split(';'):
            candidates.append(dict(candidate_id=p['psm_id']+'|sites='+s,psm_id=p['psm_id'],spectrum_id=p['spectrum_id'],
                peptide_sequence=p['peptide_sequence'],charge=p['charge'],candidate_sites=s,n_phospho=1,other_modifications=r['other_modifications']))
    save(here/'inputs/benchmark_psm.tsv',rows);save(here/'inputs/common/psm_manifest.tsv',rows)
    save(here/'inputs/common/candidate_manifest.tsv',candidates)
    save(here/'inputs/common/run_assets.tsv',read_tsv(package(ds)/'common/run_assets.tsv'))
    js(here/'inputs/input_manifest.json',dict(dataset=ds,psms=len(rows),candidate_rows=len(candidates),
        original_frozen_psms=len(frozen),source='checksum-verified full pepXML and mzXML; 6 unresolved excluded',
        historical_inputs_modified=False))
    print(ds,len(rows),'source-linked explicit heavy input',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['PXD013210','PXD004573'],default='PXD013210')
    args=p.parse_args()
    (prepare_13210 if args.dataset=='PXD013210' else prepare_4573)()
