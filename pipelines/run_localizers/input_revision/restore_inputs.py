"""Restore historical PSMs using explicit source chemistry and independent identity axes."""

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

import csv
import json
from collections import Counter
from pathlib import Path
import re
import shutil
import sys

from lxml import etree as E
from pyteomics.mass import std_aa_mass

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT,DATASETS,read_tsv,save,js,digest,freeze_for,package

BASE=ROOT/'results/nine_method_benchmark/input_revision_v2'
OLD=ROOT/'results/nine_method_benchmark/unified_rerun_v1/frozen_inputs'
REC=ROOT/'results/nine_method_benchmark/recovery_v1'
MASS={'Oxidation':15.994915,'Carbamidomethyl':57.021464}


def modifications(sequence, entries):
    nonphospho=[];phosphates=0
    for position,delta in entries:
        if not 1<=position<=len(sequence):raise ValueError('Unsupported terminal modification')
        residue=sequence[position-1]
        if residue in 'STY' and abs(delta-79.966331)<.02:
            phosphates+=1
        elif residue=='M' and abs(delta-15.994915)<.02:
            nonphospho.append(dict(position=position,residue=residue,name='Oxidation',mass_delta=MASS['Oxidation']))
        elif residue=='C' and abs(delta-57.021464)<.02:
            nonphospho.append(dict(position=position,residue=residue,name='Carbamidomethyl',mass_delta=MASS['Carbamidomethyl']))
        else:raise ValueError(f'Unresolved explicit source modification {position}:{delta}')
    return sorted(nonphospho,key=lambda m:m['position']),phosphates


def source_138(wanted):
    path=ROOT/'results/PXD000138/formal/unified_search/normalized/msfragger_target_psm.tsv'
    config=ROOT/'results/PXD000138/formal/unified_search/config/primary_msfragger.params'
    assert re.search(r'^add_C_cysteine\s*=\s*0(?:\.0*)?\s*$',config.read_text(),re.M)
    result={}
    with path.open() as handle:
        for number,row in enumerate(csv.DictReader(handle,delimiter='\t'),2):
            if row['psm_id'] not in wanted:continue
            entries=[(int(p),float(d)) for p,aa,d in re.findall(r'(\d+)([A-Z]):([-+\d.]+)',row['modification_positions'])]
            mods,n=modifications(row['peptide_sequence'],entries)
            result[row['psm_id']]=dict(sequence=row['peptide_sequence'],charge=row['precursor_charge'],
                native_scan=row['scan_number'],mods=mods,n_phospho=n,experimental_mz=row['precursor_mz'],
                source=str(path),source_row=number,source_config=str(config),
                source_pep=row['pep'],source_q=row['psm_q_value'])
    return result


def source_31171(wanted,run_ids):
    result={}
    for run in run_ids:
        path=ROOT/f'data/PXD031171/data/PXD031171/{run}.mzIdentML'
        peptides={}
        for _,element in E.iterparse(str(path),events=('end',),tag=('{*}Peptide','{*}SpectrumIdentificationResult')):
            if E.QName(element).localname=='Peptide':
                sequence=element.findtext('{*}PeptideSequence')
                entries=[(int(m.get('location')),float(m.get('monoisotopicMassDelta'))) for m in element.findall('{*}Modification')]
                peptides[element.get('id')]=(sequence,entries)
            else:
                match=re.search(r'\bscan=(\d+)',element.get('spectrumID',''))
                if match:
                    for item in element.findall('{*}SpectrumIdentificationItem'):
                        pid=f'PXD031171:{run}.raw:scan={match[1]}:published_sii={item.get("id")}'
                        if pid not in wanted:continue
                        seq,entries=peptides[item.get('peptide_ref')]
                        mods,n=modifications(seq,entries)
                        result[pid]=dict(sequence=seq,charge=item.get('chargeState'),native_scan=match[1],
                            mods=mods,n_phospho=n,experimental_mz=item.get('experimentalMassToCharge'),
                            calculated_mz=item.get('calculatedMassToCharge'),pass_threshold=item.get('passThreshold'),
                            source=str(path),source_sii=item.get('id'),source_native_id=element.get('spectrumID'))
            element.clear()
    return result


def write_queue(dest,rows,truth,assets):
    candidates=[]
    for row in rows:
        for site in row['candidate_sites'].split(';'):
            candidates.append(dict(candidate_id=row['psm_id']+'|sites='+site,psm_id=row['psm_id'],
                spectrum_id=row['spectrum_id'],peptide_sequence=row['peptide_sequence'],charge=row['charge'],
                candidate_sites=site,n_phospho=1,other_modifications=row['other_modifications']))
    save(dest/'benchmark_psm.tsv',rows);save(dest/'common/psm_manifest.tsv',rows)
    save(dest/'common/candidate_manifest.tsv',candidates);save(dest/'verified_truth.tsv',truth)
    save(dest/'common/run_assets.tsv',assets)
    js(dest/'freeze_manifest.json',dict(input_version='input_revision_v2',input_psms=len(rows),
        candidate_rows=len(candidates),psm_sha256=digest(dest/'benchmark_psm.tsv'),
        source_chemistry='Per-PSM original identification modifications; unmodified C remains unmodified',
        truth_rules='T1/T2/T3 unchanged',global_fixed_C_exclusion=False,
        precursor_10ppm_not_global_gate=True,historical_files_modified=False))


def main():
    if (BASE/'restoration_manifest.json').exists():raise RuntimeError('Input revision already exists; do not overwrite')
    BASE.mkdir(parents=True,exist_ok=True)
    truth_by_dataset={ds:{} for ds in ['PXD000138','PXD031171']}
    for row in read_tsv(REC/'truth_mapping_audit.tsv'):
        if row['dataset'] in truth_by_dataset and row.get('truth_status')=='VERIFIED':
            truth_by_dataset[row['dataset']][row['psm_id']]=row
    native={(Path(r['raw_path']).name,r['scan_number']):r for r in read_tsv(ROOT/'tools/synthetic_dda_mapping_validation/resolution_round4/native_thermo_headers.tsv')}
    integrity={r['raw_file']:r for r in read_tsv(ROOT/'tools/synthetic_dda_mapping_validation/resolution_round4/PXD031171_RAW_integrity.tsv')}
    old_excluded={r['psm_id']:r for r in read_tsv(ROOT/'results/nine_method_benchmark/finalization_v1/frozen_inputs/excluded_psms.tsv')}
    all_audits=[];summaries=[]
    for ds in DATASETS:
        if ds not in truth_by_dataset:
            dest=BASE/'full_inputs'/ds;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.is_symlink():assert dest.resolve()==(OLD/ds).resolve()
            else:dest.symlink_to(OLD/ds,target_is_directory=True)
            continue
        historical=read_tsv(freeze_for(ds));wanted={r['psm_id'] for r in historical}
        originals=source_138(wanted) if ds=='PXD000138' else source_31171(wanted,{r['run_id'] for r in historical})
        old_rows={r['psm_id']:r for r in read_tsv(OLD/ds/'benchmark_psm.tsv')}
        common={r['spectrum_id']:r for r in read_tsv(package(ds)/'common/psm_manifest.tsv')}
        assets=read_tsv(OLD/ds/'common/run_assets.tsv')
        full=[];truths=[];delta=[];delta_truth=[];pending=[]
        for psm in historical:
            pid=psm['psm_id'];source=originals.get(pid);truth=truth_by_dataset[ds].get(pid)
            if not truth:raise ValueError('Historical PSM lacks verified independent truth: '+pid)
            row=dict(psm,**{k:v for k,v in common[psm['spectrum_id']].items() if k not in psm})
            failures=[];diagnostic=[]
            if not source:failures.append('ORIGINAL_IDENTIFICATION_RECORD_NOT_FOUND')
            else:
                if source['sequence']!=psm['peptide_sequence'] or str(source['charge'])!=psm['charge'] or source['native_scan']!=psm['native_scan'] or source['n_phospho']!=1:
                    failures.append('ORIGINAL_SEQUENCE_CHARGE_SCAN_OR_PHOSPHATE_COUNT_MISMATCH')
                row['other_modifications']=json.dumps(source['mods'],separators=(',',':'))
                row['oxidation_sites']=';'.join(str(m['position']) for m in source['mods'] if m['name']=='Oxidation')
                row['precursor_mz']=source['experimental_mz']
                row['source_identification_file']=source['source']
                row['source_nonphospho_modification_signature']=row['other_modifications']
                theoretical=(sum(std_aa_mass[c] for c in psm['peptide_sequence'])+18.010564684+79.966331+sum(m['mass_delta'] for m in source['mods']))/int(psm['charge'])+1.00727646677
                row['source_theoretical_precursor_mz']=theoretical
                row['source_precursor_error_ppm']=(float(source['experimental_mz'])/theoretical-1)*1e6
                if source.get('calculated_mz'):
                    if abs(float(source['calculated_mz'])-theoretical)>1e-4:failures.append('EXPLICIT_PEPTIDE_COMPOSITION_CALCULATED_MASS_MISMATCH')
                if ds=='PXD031171':
                    header=native.get((psm['raw_file'],psm['native_scan']),{})
                    identity=header.get('status')=='NATIVE_RAW_API_READ' and header.get('ms_order')=='Ms2' and header.get('trailer_charge')==psm['charge'] and re.search(r'\bscan=(\d+)',header.get('native_id','')).group(1)==source['native_scan'] and abs(float(header.get('retention_time_minutes',-99))-float(psm['retention_time_min']))<=.02
                    identity=identity and integrity.get(psm['raw_file'],{}).get('sha1_matches')=='True' and source['pass_threshold']=='true'
                    if not identity:failures.append('NATIVE_RAW_SCAN_CHARGE_RT_OR_ORIGINAL_SII_IDENTITY_MISMATCH')
                    row['native_isolation_precursor_mz']=header.get('precursor_mz','')
                    row['native_monoisotopic_precursor_mz']=header.get('monoisotopic_mz','')
                    row['precursor_mz_semantics']='ORIGINAL_ACCEPTED_SII_EXPERIMENTAL_MZ; isolation and trailer m/z recorded separately'
                    offsets=[(float(header[k])/float(source['experimental_mz'])-1)*1e6 for k in ['precursor_mz','monoisotopic_mz'] if header.get(k) not in (None,'','NR','0','0.0000')]
                    if not offsets or min(map(abs,offsets))>10:diagnostic.append('NATIVE_ISOLATION_OR_TRAILER_MZ_DIFFERS_GT10PPM;NOT_A_SCAN_IDENTITY_FAILURE')
                else:
                    if not truth['spectrum_identity'].startswith('PASS'):failures.append('PRIOR_VERIFIED_SPECTRUM_IDENTITY_NOT_PASS')
                    row.update(identification_pep=source['source_pep'],identification_qvalue=source['source_q'])
            row.update(dataset=ds,benchmark_psm_id=pid,n_phospho=1,input_version='input_revision_v2',
                identification_quality=truth['identification_quality'],restoration_input_status='READY' if not failures else 'PENDING_INPUT_REPAIR')
            annotated=dict(truth,chemical_consistency='PASS_EXPLICIT_ORIGINAL_PEPTIDE_MODIFICATIONS' if source else 'PENDING_SOURCE',
                spectrum_identity='PASS_NATIVE_RAW_SCAN_CHARGE_RT_ORIGINAL_SII' if ds=='PXD031171' and not failures else truth['spectrum_identity'],
                precursor_consistency='DIAGNOSTIC_DIFFERENCE_RETAINED' if diagnostic else 'PASS_ORIGINAL_SOURCE_FIELDS',
                method_eligibility='PER_METHOD; NOT_A_GLOBAL_TRUTH_GATE')
            full.append(row);truths.append(annotated)
            old=old_rows.get(pid)
            def chem_signature(record):
                return sorted((int(m['position']),m['name'],round(float(m['mass_delta']),6)) for m in json.loads(record.get('other_modifications') or '[]'))
            scoring_changed=old is None or old['peptide_sequence']!=row['peptide_sequence'] or old['charge']!=row['charge'] or abs(float(old['precursor_mz'])-float(row['precursor_mz']))>1e-8 or chem_signature(old)!=chem_signature(row)
            if scoring_changed and not failures:delta.append(row);delta_truth.append(annotated)
            if failures:pending.append(row)
            all_audits.append(dict(dataset=ds,psm_id=pid,previously_in_usable_input=old is not None,
                previous_global_exclusion=old_excluded.get(pid,{}).get('exclusion_reasons',''),truth_validity='VERIFIED',
                source_file=source['source'] if source else '',source_modifications=row.get('other_modifications'),
                input_status=row['restoration_input_status'],scoring_input_changed=scoring_changed,
                rerun_required=scoring_changed and not failures,diagnostic=';'.join(diagnostic),remaining_input_blockers=';'.join(failures)))
        assert len(full)==len(historical)
        write_queue(BASE/'full_inputs'/ds,full,truths,assets)
        write_queue(BASE/'delta_inputs'/ds,delta,delta_truth,assets)
        if pending:save(BASE/'pending_inputs'/f'{ds}.tsv',pending)
        summaries.append(dict(dataset=ds,historical_psms=len(historical),previous_usable_psms=len(old_rows),
            restored_master_psms=len(full),new_runnable_psms=sum(r['psm_id'] not in old_rows for r in delta),
            total_delta_rerun_psms=len(delta),pending_input_psms=len(pending)))
        print(summaries[-1],flush=True)
    save(BASE/'restoration_audit.tsv',all_audits)
    js(BASE/'restoration_manifest.json',dict(datasets=summaries,truth_rules='T1/T2/T3 unchanged',
        no_global_fixed_C_exclusion=True,no_global_10ppm_exclusion=True,source_precursor_fields_not_inferred=True,
        historical_freezes_preserved=True,requires_delta_native_execution=True))


if __name__=='__main__':main()
