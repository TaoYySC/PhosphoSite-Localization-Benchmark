"""Export the ten foundational PSM-by-nine-method tables from selected native outputs."""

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
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile
from lxml import etree

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT, DATASETS, METHODS, read_tsv, digest

BASE = ROOT / 'results/nine_method_benchmark/unified_rerun_v1'
VIEW = BASE / 'current_view_v3'
OUT = BASE / 'psm_prediction_tables'
META = OUT / 'metadata'


def snapshot_signature():
    selection = VIEW / 'selected_results.csv'
    parts = [digest(selection)]
    with selection.open() as handle:
        for row in csv.DictReader(handle):
            source = Path(row['source']) / 'evaluation/psm_results.parquet'
            stat = source.stat()
            parts.append(f'{source}:{stat.st_size}:{stat.st_mtime_ns}')
    return hashlib.sha256('\n'.join(parts).encode()).hexdigest()


def atomic_csv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def text(value):
    return '' if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)


def validate_workbook(path, reports):
    ns = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    checks=[]
    with zipfile.ZipFile(path) as archive:
        definition=etree.fromstring(archive.read('xl/workbook.xml'))
        sheets=definition.findall('s:sheets/s:sheet',ns)
        assert [s.get('name') for s in sheets] == [r['dataset'] for r in reports]
        for index,report in enumerate(reports,1):
            count=0;header=None
            with archive.open(f'xl/worksheets/sheet{index}.xml') as stream:
                for _,row in etree.iterparse(stream, events=('end',), tag='{'+ns['s']+'}row'):
                    count+=1
                    if count==1:
                        header=[''.join(cell.itertext()) for cell in row]
                    row.clear()
                    while row.getprevious() is not None:
                        del row.getparent()[0]
            assert count==report['rows']+1,(report['dataset'],count)
            assert header[-9:]==METHODS,(report['dataset'],header)
            checks.append(dict(dataset=report['dataset'],excel_data_rows=count-1,nine_tool_columns_verified=True))
    return checks


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    META.mkdir(exist_ok=True)
    selection_file = VIEW / 'selected_results.csv'
    with selection_file.open() as handle:
        selections = {(r['dataset'], r['method']): r for r in csv.DictReader(handle)}
    selection_hash = digest(selection_file)
    workbook = Workbook(write_only=True)
    reports, inventory, audits = [], [], []
    source_snapshot = snapshot_signature()
    for dataset in DATASETS:
        inp = BASE / 'frozen_inputs' / dataset
        inputs = read_tsv(inp / 'benchmark_psm.tsv')
        truth = {r['psm_id']: r for r in read_tsv(inp / 'verified_truth.tsv')}
        ids = [r['psm_id'] for r in inputs]
        assert len(ids) == len(set(ids)) and set(ids) == set(truth), dataset
        cells = {}
        for method in METHODS:
            selected = selections.get((dataset, method))
            if selected is None:
                cells[method] = {}
                inventory.append(dict(dataset=dataset, method=method, status='PENDING_EXECUTION_OR_EVALUATION',
                    source='', source_psm_rows=0, native_predictions=0, method_evaluable_psms=0,
                    pending_native_psms=len(inputs), unsupported_psms=0,
                    method_variant='', result_use='', source_sha256=''))
                continue
            source = Path(selected['source']) / 'evaluation/psm_results.parquet'
            records = pd.read_parquet(source).to_dict('records')
            mapping = {r['psm_id']: r for r in records}
            assert len(mapping) == len(records) == len(inputs) and set(mapping) == set(ids), (dataset, method)
            for psm in inputs:
                row = mapping[psm['psm_id']]
                assert row['spectrum_id'] == psm['spectrum_id'], (dataset, method, psm['psm_id'])
                assert row['peptide_sequence'] == psm['peptide_sequence'] and int(row['charge']) == int(psm['charge'])
                assert text(row['truth_sites']) == truth[psm['psm_id']]['true_phospho_sites']
                allowed = {int(x) for x in psm['candidate_sites'].split(';')}
                prediction = text(row['top_isoform_sets'])
                if prediction:
                    observed = {int(v) for group in prediction.split('|') for v in group.split(';')}
                    assert observed <= allowed, (dataset, method, psm['psm_id'], prediction)
            cells[method] = mapping
            inventory.append(dict(dataset=dataset, method=method, status='AVAILABLE_SELECTED_NATIVE_RESULT',
                source=str(source), source_psm_rows=len(records),
                native_predictions=sum(bool(text(r['top_isoform_sets'])) for r in records),
                method_evaluable_psms=sum(bool(r['method_evaluable']) for r in records),
                pending_native_psms=sum(str(r['prediction_state']).startswith('pending') for r in records),
                unsupported_psms=sum(not bool(r['method_supported']) for r in records),
                method_variant=selected['method_variant'], result_use=selected['result_use'], source_sha256=digest(source)))
        fields = ['psm_id', 'spectrum_id', 'raw_file', 'native_scan', 'peptide_sequence', 'charge',
                  'n_phospho', 'verified_truth_sites', 'precursor_mz', 'retention_time_min',
                  'other_modifications', *METHODS]
        rows, statuses, eligible, confidence, errors, variants, origins = [], [], [], [], [], [], []
        for psm in inputs:
            pid = psm['psm_id']
            output = {key: psm.get(key, '') for key in fields if key not in METHODS}
            output['verified_truth_sites'] = truth[pid]['true_phospho_sites']
            status_row = dict(psm_id=pid)
            eligible_row = dict(psm_id=pid)
            confidence_row = dict(psm_id=pid)
            reason_row = dict(psm_id=pid)
            variant_row = dict(psm_id=pid)
            origin_row = dict(psm_id=pid)
            for method in METHODS:
                record = cells[method].get(pid)
                variant_row[method] = text(record.get('native_method_variant', selections.get((dataset, method), {}).get('method_variant', ''))) if record else ''
                origin_row[method] = text(record.get('native_prediction_source', selections.get((dataset, method), {}).get('source', ''))) if record else ''
                if record is None:
                    output[method] = 'NA'
                    status_row[method] = 'PENDING_EXECUTION_OR_EVALUATION'
                    eligible_row[method] = 'NA'
                    confidence_row[method] = 'NA'
                    reason_row[method] = 'CELL_RESULT_NOT_AVAILABLE_YET'
                    continue
                prediction = text(record['top_isoform_sets'])
                output[method] = prediction if prediction else 'NA'
                # Keep predictions even if they cannot enter strict accuracy evaluation.
                # The independent status and evaluability tables carry that distinction.
                status = str(record['prediction_state']).upper()
                if not bool(record['tie_set_complete']) and prediction:
                    status = 'INCOMPLETE_NATIVE_TIE_SET'
                if not prediction and bool(record['method_supported']) and not status.startswith('PENDING'):
                    status = 'NO_VALID_NATIVE_OUTPUT'
                status_row[method] = status
                eligible_row[method] = bool(record['method_evaluable'])
                confidence_row[method] = record['confidence'] if pd.notna(record['confidence']) else 'NA'
                reason_row[method] = text(record['exclusion_reason'])
                if not prediction and record['method_evaluable']:
                    raise ValueError('Evaluable PSM has no native prediction')
            rows.append(output)
            statuses.append(status_row);eligible.append(eligible_row)
            confidence.append(confidence_row);errors.append(reason_row)
            variants.append(variant_row);origins.append(origin_row)
        path = OUT / (dataset + '_psm_predictions.csv')
        atomic_csv(path, rows, fields)
        for name, table in [('prediction_status', statuses), ('method_evaluable', eligible),
                            ('confidence', confidence), ('exclusion_reason', errors),
                            ('native_method_variant', variants), ('native_prediction_source', origins)]:
            atomic_csv(META / (dataset + '_' + name + '.csv'), table, ['psm_id', *METHODS])
        sheet = workbook.create_sheet(dataset)
        sheet.freeze_panes = 'F2'
        sheet.auto_filter.ref = f'A1:T{len(rows)+1}'
        sheet.append(fields)
        for row in rows:
            # Explicit text cells prevent spectrum identifiers or scientific strings
            # being reinterpreted as formulas or spreadsheet numbers.
            excel_row = []
            for column in fields:
                cell = WriteOnlyCell(sheet, value=str(row[column]))
                cell.data_type = 's'
                excel_row.append(cell)
            sheet.append(excel_row)
        reports.append(dict(dataset=dataset, rows=len(rows), method_columns=len(METHODS),
            methods_with_outputs=sum(bool(cells[m]) for m in METHODS), csv=str(path), sha256=digest(path),
            available_native_prediction_counts={m: sum(r[m] != 'NA' for r in rows) for m in METHODS}))
        # Read the exported artifact back; validate exact order and cell content.
        with path.open(encoding='utf-8-sig') as handle:
            readback = list(csv.DictReader(handle))
        assert [r['psm_id'] for r in readback] == ids
        assert list(readback[0]) == fields
        assert all(r[m] == original[m] for r, original in zip(readback, rows) for m in METHODS)
        audits.append(dict(dataset=dataset, input_rows=len(inputs), exported_rows=len(readback),
            duplicate_psm_ids=0, nine_prediction_columns_verified=True,
            physical_spectrum_sequence_charge_identity_verified=True,
            exact_source_predictions_and_ties_preserved=True, csv_readback_passed=True))
    workbook_path = OUT / 'TEN_DATASET_PSM_PREDICTIONS.xlsx'
    temporary = OUT / 'TEN_DATASET_PSM_PREDICTIONS.partial.xlsx'
    workbook.save(temporary)
    temporary.replace(workbook_path)
    workbook_checks=validate_workbook(workbook_path,reports)
    (META/'workbook_validation.json').write_text(json.dumps(dict(sheets=workbook_checks,
        dataset_sheets_verified=10,total_psms=sum(r['rows'] for r in reports),
        workbook_sha256=digest(workbook_path)),indent=2)+'\n')
    atomic_csv(META / 'prediction_source_inventory.csv', inventory, list(inventory[0]))
    atomic_csv(META / 'table_validation.csv', audits, list(audits[0]))
    manifest = dict(updated_utc=pd.Timestamp.now(tz='UTC').isoformat(),
        datasets=len(reports), total_psms=sum(r['rows'] for r in reports), methods=METHODS,
        selected_cells=sum(r['status']=='AVAILABLE_SELECTED_NATIVE_RESULT' for r in inventory),
        selected_results_manifest=str(selection_file), selected_results_sha256=selection_hash,
        source_snapshot_signature=source_snapshot,
        primary_tables=reports, workbook=str(workbook_path), workbook_sha256=digest(workbook_path),
        prediction_encoding='One-based residue positions in the stripped peptide; | separates tied top isoforms; ; joins sites within a multisite isoform.',
        missing_value='NA: consult metadata/<dataset>_prediction_status.csv for pending, unsupported or missing native output.',
        raw_predictions_vs_evaluation='Prediction cells preserve selected native top sets even if not formally evaluable. Filter using metadata/<dataset>_method_evaluable.csv.',
        method_variants='See metadata/prediction_source_inventory.csv; heavy DeepFLR remains exploratory and heavy DeepMS2 is an explicit pDeep2 alternative.',
        pending_native_psm_method_pairs=sum(r['pending_native_psms'] for r in inventory),
        historical_freezes_modified=False, complete_ninety_cells=len(inventory)==90 and all(r['status']=='AVAILABLE_SELECTED_NATIVE_RESULT' and r['pending_native_psms']==0 for r in inventory))
    temporary = OUT / 'manifest.json.partial'
    temporary.write_text(json.dumps(manifest, indent=2)+'\n');temporary.replace(OUT / 'manifest.json')
    (OUT / 'README.txt').write_text(
        'Ten foundational PSM prediction tables\n'
        'Each CSV has the full frozen PSM cohort in original order, metadata and nine method columns.\n'
        'The Excel workbook contains the identical ten tables as ten dataset sheets.\n'
        'Prediction positions are 1-based within peptide_sequence. Example: 4 is a unique top site; 4|9 is an unresolved top tie.\n'
        'Do not replace ties with the first site. Missing values are NA, never zero or guessed predictions.\n'
        'metadata/*_prediction_status.csv distinguishes pending, unsupported, missing and valid unique/tied results.\n'
        'metadata/*_method_evaluable.csv determines which PSM predictions can enter strict accuracy evaluation.\n'
        'metadata/prediction_source_inventory.csv records corrected native sources, variants and exploratory scope.\n'
        'Verified truth is independent of method eligibility. All full-cohort rows remain in these tables.\n')
    print(f'Exported {len(reports)} tables, {manifest["total_psms"]} PSMs, {manifest["selected_cells"]}/90 selected cells; CSV readback checks passed.', flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');parser.add_argument('--benchmark-root',type=Path);parser.add_argument('--view-name',default='current_view_v3');args=parser.parse_args()
    if args.benchmark_root:
        BASE=args.benchmark_root.resolve();VIEW=BASE/args.view_name;OUT=BASE/'psm_prediction_tables';META=OUT/'metadata'
    last_signature=None
    if args.watch and (OUT/'manifest.json').exists():
        last_signature=json.loads((OUT/'manifest.json').read_text()).get('source_snapshot_signature')
    while True:
        with (BASE/'.expanded_results.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            signature=snapshot_signature()
            if signature!=last_signature:
                export();last_signature=signature
        if not args.watch:break
        time.sleep(60)
