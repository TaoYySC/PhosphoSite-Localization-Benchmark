"""Rebuild the Figure 4 prediction block for archived spectra and predictions."""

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

import ast
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEST = DATA / "Figure5_Reproducibility"
ROOT = DATA
FINAL = ROOT / 'Figure5_Final'
MAIN = ROOT / 'results/manuscript_figures/main'
TARGET = MAIN / 'Figure4_Targeted_Diagnostic_Information_Utilization'
DEV = TARGET / 'input_manifest'
FEATURES = MAIN / 'Figure4_Condition_Dependent_Information_Utilization/source_feature_definitions'
FIG1 = MAIN / 'Figure1_Benchmark/ten_dataset_v2/plot_data'
K = 'psm_id'


def load_kernel():
    source = (Path(__file__).resolve().parent / 'integration_prediction_kernel.py').read_text()
    module = ast.parse(source)
    # Reuse the archived scientific computations without executing its output-writing driver.
    kernel = {'S': DEV, 'np': np}
    exec(source.split('ms = ', 1)[0], kernel)
    exec('import functools', kernel)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) or (isinstance(node, ast.Assign) and
                isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('ms','pd3','mapping','layers')):
            exec(ast.unparse(node), kernel)
    loop = next(node for node in ast.walk(module) if isinstance(node, ast.For) and ast.unparse(node.target) == '(kind, labels)')
    render = ast.unparse(loop).split('    records = []', 1)[1]
    render = '    records = []' + render
    start = render.index('        dec = candidate_decoration')
    end = render.index('        keys = ', start)
    render = render[:start] + '        raw = providers[kind].get(s)\n' + render[end:]
    exec('def compute_provider(kind, labels, providers, seq, ox, sites, x, y, order, features, coverage, edges, pid, charge, cache):\n    k = len(sites)\n' + render.replace('        continue', '        return') + '\n', kernel)
    return kernel


def reassemble(kernel, row, query, dm, p3, flr, cache):
    sites = str(row.candidate_sites).split(';')
    seq = row.peptide_sequence
    mods = json.loads(row.other_modifications)
    ox = ';'.join(str(m['position']) for m in mods if m['name'] == 'Oxidation')
    charge = int(row.charge)
    pid = row.psm_id
    providers = {kind: {} for kind in ('ms', 'p3', 'flr')}
    for site in sites:
        dec = kernel['candidate_decoration'](seq, site, ox)
        providers['ms'][site] = dm.get((seq, kernel['decoration_to_deepms2_modification'](seq, dec), charge))
        providers['p3'][site] = p3.get(f"{seq}|{kernel['decoration_to_pdeep3_modinfo'](seq, dec)}|{charge}")
        matrix = flr.get((pid, site))
        providers['flr'][site] = None if matrix is None else kernel['deepflr_matrix_to_ion_number_vectors'](np.exp2(matrix) - 1)
    order = query[:, 0].argsort()
    x = query[order, 0]
    y = np.sqrt(query[order, 1] / query[:, 1].max())
    features = [{K: pid, 'site': site} for site in sites]
    coverage, edges = [], []
    for kind, labels in [('ms', kernel['layers'][:6]), ('p3', ['p3']), ('flr', ['flr'])]:
        # The extracted loop uses continue to skip an incomplete provider.
        kernel['compute_provider'](kind, labels, providers, seq, ox, sites, x, y, order, features, coverage, edges, pid, charge, cache)
    mask = np.zeros((len(query), len(sites)), bool)
    for _, site, peak, _, raw, _, _, joint, support, _ in edges:
        if any(v is not None and v > 0 for v in (raw, joint, support)):
            mask[peak, sites.index(site)] = True
    order = query[:, 0].argsort(kind='stable')
    mask = mask[order]
    intensity = query[order, 1].astype(float)
    specificity = 1 - mask.mean(1)
    depth = mask.sum(1)[:, None]
    weights = np.sqrt(intensity / intensity.max())
    summaries = [mask.sum(0), (mask * (weights * specificity)[:, None]).sum(0),
                 (mask & (depth == 1)).sum(0), (mask & (depth > 1)).sum(0)]
    for i, item in enumerate(features):
        for name, value in zip(('count', 'specific', 'exclusive', 'shared'), summaries):
            item[f'MP_{name}'] = value[i]
    for _, site, kind, record, missing, valid in coverage:
        item = features[sites.index(site)]
        item.update({f'P_{kind}_record': record, f'P_{kind}_valid': valid,
                     f'P_{kind}_missing_channels': len(missing.split(',')) if missing else 0})
    return features


def load_ms(paths):
    records = {}
    for path in paths:
        charge = int(path.name.split('charge')[1].split('.')[0])
        for row in json.loads(path.read_text()):
            records[row['peptide'], row.get('modification') or '', charge] = row['ions']
    return records


def load_p3(paths, mapping):
    records = {}
    for path in paths:
        channels = None
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if line.startswith('TITLE='):
                    channels = records.setdefault(line[6:], {})
                elif channels is not None and '=' in line:
                    name, values = line.split('=', 1)
                    if name in mapping:
                        channel = mapping[name]
                        values = [max(0, float(v or 0)) for v in values.split(',')]
                        channels[channel] = values[::-1] if channel.startswith('y') else values
    return records


def load_external_flr(path):
    if not path.is_file():
        return {}
    manifest = pd.read_table(path.parent / 'candidate_scores.tsv', dtype=str).set_index('candidate_id')
    archive = np.load(path, allow_pickle=True)
    field = ('native_light_model_prediction' if 'native_light_model_prediction' in archive
             else 'raw_predicted_intensities')
    output = {}
    for cid, matrix in zip(archive['candidate_id'], archive[field]):
        row = manifest.loc[cid]
        if matrix.shape == (len(row.peptide_sequence) - 1, 36) and np.isfinite(matrix).all():
            output[row.psm_id, row.candidate_sites] = matrix
    return output


def main():
    kernel = load_kernel()
    blocks = json.loads((FEATURES / 'blocks.json').read_text())
    terms = blocks['P_mass'] + blocks['P_intensity'] + blocks['MP']
    dev_data = pd.read_csv(DEV / 'partitions.csv', dtype={'candidate_sites': str})
    archived = pd.read_parquet(FEATURES / 'candidate_features.parquet', columns=[K, 'site', *terms]).set_index([K, 'site'])
    payload = pickle.load((DEV / 'payload.pkl').open('rb'))
    for dataset, group in dev_data.groupby('dataset'):
        dm = load_ms(sorted(DEV.glob(f'{dataset}*ions.json')))
        p3 = load_p3([DEV / f'{dataset}.txt'], kernel['mapping'])
        table = pd.read_table(DEV / f'{dataset}candidate_manifest.tsv', dtype=str)
        matrices = np.load(DEV / f'{dataset}candidate_spectra.npz', allow_pickle=True)['prediction']
        predictions = dict(zip(zip(table.psm_id, table.candidate_sites), matrices))
        cache = {}
        records = []
        for row in group.sample(n=64, random_state=51).itertuples():
            spectrum = payload[row.psm_id]
            row = row._replace() if hasattr(row, 'charge') else type('Record', (), {**row._asdict(), 'charge': spectrum['charge']})()
            records.extend(reassemble(kernel, row, spectrum['query'], dm, p3, predictions, cache))
        frame = pd.DataFrame(records).set_index([K, 'site']).reindex(columns=terms).fillna(0).astype(float)
        np.testing.assert_allclose(frame, archived.loc[frame.index, terms].astype(float), atol=1e-12, rtol=0)
        print(dataset, '64 reference PSMs match all archived P features', flush=True)
    del payload, archived, predictions, matrices

    sys.path.insert(0, str(CODE / "pipelines/external_evaluation/validation"))
    from pipelines.external_evaluation.validation.recover_external_features import xml_records
    availability = pd.read_table(FINAL / 'dataset_availability_audit.tsv').fillna('')
    spectra = pd.read_table(FINAL / 'external_feature_audit.tsv')
    meta = pd.read_parquet(FIG1 / 'input_psms.parquet').merge(spectra[[K, 'spectrum_source']], on=K)
    result, audit = [], []
    for row in availability.itertuples():
        dataset = row.dataset
        dm_path = Path(row.deepms2_source_example)
        dm = load_ms(sorted(dm_path.parent.glob('*.prediction.ions.json'))) if row.deepms2_source_example else {}
        backup = ROOT / 'results' / dataset / 'benchmark_inputs/msfragger_primary/native/phossight_paper_native/global/pdeep3/predictions.txt'
        p3_paths = [Path(row.pdeep3_source_example)] if row.pdeep3_source_example else ([backup] if backup.is_file() else [])
        p3 = load_p3(p3_paths, kernel['mapping'])
        flr = load_external_flr(Path(row.deepflr_source_example))
        cache = {}
        for xml, group in meta[meta.dataset.eq(dataset)].groupby('spectrum_source'):
            queries = xml_records(Path(xml))
            for psm in group.itertuples():
                unsupported = sorted({mod['name'] for mod in json.loads(psm.other_modifications)} - {'Oxidation'})
                receipt = {K: psm.psm_id, 'dataset': dataset, 'unsupported_modifications': '|'.join(unsupported)}
                if unsupported or psm.spectrum_id not in queries or int(psm.n_phospho) != 1:
                    audit.append(receipt | {'P_complete': False, 'status': ('Unsupported chemistry' if unsupported else 'Ineligible spectrum')})
                    continue
                rows = reassemble(kernel, psm, queries[psm.spectrum_id], dm, p3, flr, cache)
                providers = {f'{kind}_complete': all(r.get(f'P_{kind}_valid', False) for r in rows)
                             for kind in ('ms','p3','flr')}
                complete = all(providers.values())
                audit.append(receipt | providers | {'P_complete': complete, 'status': 'Complete' if complete else 'Incomplete predictor coverage'})
                if complete:
                    result.extend(rows)
        print(dataset, sum(x['P_complete'] for x in audit if x['dataset'] == dataset), flush=True)
    table = pd.DataFrame(audit)
    table.to_csv(DEST / 'prediction_coverage.tsv', sep='\t', index=False, na_rep='NA')
    table.groupby(['dataset','status']).size().rename('psms').to_csv(DEST / 'prediction_coverage_summary.tsv', sep='\t')
    pd.DataFrame(result).reindex(columns=[K, 'site', *terms]).fillna(0).to_parquet(DEST / 'external_P_features.parquet', index=False)


if __name__ == '__main__':
    main()
