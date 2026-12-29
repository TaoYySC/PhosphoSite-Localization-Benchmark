"""Rebuild Figure 4 T and P candidate features for PSMs added by Prosit-PTM.

Archived PSMs keep the frozen candidate feature table. New PSMs use the same
PhosphoRS query peaks, native StandardBY ladder, theoretical additions, and
prediction matching. Both generators are checked against archived PSMs first.
"""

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

import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent
ROOT = DATA
MAIN = ROOT / 'results/manuscript_figures/main'
TARGET = MAIN / 'Figure4_Targeted_Diagnostic_Information_Utilization'
ARCHIVE = MAIN / 'Figure4_Condition_Dependent_Information_Utilization'
DEV = TARGET / 'input_manifest'
CACHE = W / 'inputs/annotations'
EXPORTER = ROOT / 'results/relocalization_v2/e20_native_receivers/build/phosphors/ExportAnnotated.exe'
FAMILIES = ['ladder', 'charge', 'phosphate', 'a', 'water', 'ammonia']
SCHEMES = ['StandardBY', 'HighCharge_PTM', 'Phosphate_ST', 'AIons_PTM', 'WaterNL_Andromeda', 'AmmoniaNL_Andromeda']
K = 'psm_id'

sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.integration_features import presence, support_stats  # noqa: E402
from phosloc.features_p import load_kernel, load_ms, load_p3, reassemble  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'archived_variants', CODE / 'src/phosloc/fragment_variants.py')
_variant = importlib.util.module_from_spec(_spec)
_variant.np = np
_spec.loader.exec_module(_variant)


def recover_t(query, peptide):
    peaks = query[np.argsort(query[:, 0], kind='stable')].astype(float)
    x, y = peaks.T
    if not np.isfinite(peaks).all() or y.max() <= 0 or np.any(y < 0):
        raise ValueError('Unusable experimental peak list')
    sites = sorted(peptide['sites'])
    choices = [_variant.variants(peptide, site, ('RestrictedLadder', *SCHEMES)) for site in sites]
    weights = np.sqrt(y / y.max())
    total = np.zeros((len(x), len(sites)), bool)
    values = {}
    for name, scheme in zip(FAMILIES, SCHEMES):
        additional = []
        for j, choice in enumerate(choices):
            original = choice['StandardBY']
            reference = choice['RestrictedLadder'] if name == 'ladder' else original
            old_ids = set(map(_variant.identity, reference))
            existing = {round(float(i['Mz']), 6) for i in original}
            additional.extend(
                (j, mz) for mz in sorted({round(float(i['Mz']), 6) for i in choice[scheme]
                                          if _variant.identity(i) not in old_ids} - existing))
        ix = np.array([j for j, _ in additional], int)
        masses = np.array([mz for _, mz in additional], float)
        mask = presence(x, masses, ix, len(sites))
        total |= mask
        values[f'T_{name}_available'] = np.bincount(ix, minlength=len(sites))
        values[f'T_{name}_weighted'] = support_stats(mask, weights)['specific']
    values.update({f'MT_{k}': v for k, v in support_stats(total, weights).items()})
    return pd.DataFrame({'site': sites, **values})


def xml_queries(path):
    spectra = {}
    for _, item in ET.iterparse(path, events=('end',)):
        if item.tag == 'Spectrum' and item.attrib.get('Name'):
            text = item.findtext('Peaks') or ''
            if text:
                spectra[item.attrib['Name']] = np.array(
                    [[float(x) for x in peak.split(':')] for peak in text.split(',')])
            item.clear()
    return spectra


def index_xml(datasets):
    found = {}
    roots = []
    for dataset in datasets:
        roots.extend([
            ROOT / f'results/nine_method_benchmark/input_revision_v2/runs/{dataset}/PhosphoRS',
            ROOT / f'results/nine_method_benchmark/unified_rerun_v1/runs/{dataset}/PhosphoRS',
        ])
    for base in roots:
        if not base.exists():
            continue
        for path in base.rglob('input.xml'):
            for sid in xml_queries(path):
                found.setdefault(sid, path)
    return found


def annotate(xml, spectrum_ids):
    token = hashlib.sha256((str(xml) + '\n' + '\n'.join(sorted(spectrum_ids))).encode()).hexdigest()[:18]
    cache = CACHE / token
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / 'ions.jsonl'
    if not path.is_file():
        (cache / 'ids.txt').write_text('\n'.join(sorted(spectrum_ids)) + '\n')
        temporary = cache / 'ions.pending.jsonl'
        cmd = ['docker', 'run', '--rm', '--pull', 'never', '--network', 'none',
               '--user', f'{os.getuid()}:{os.getgid()}',
               '-v', f'{ROOT}:{ROOT}:ro', '-v', f'{cache}:{cache}:rw',
               '--entrypoint', 'mono', 'mono:6.12.0.182',
               str(EXPORTER), str(xml), str(cache / 'ids.txt'), str(temporary)]
        with (cache / 'export.log').open('w') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0 or not temporary.exists():
            raise RuntimeError(f'PhosphoRS annotation failed for {xml}')
        temporary.replace(path)
    records = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            ions = [dict(Series=i['Series'], Ordinal=int(i['Ordinal']), Charge=int(i['Charge']),
                         Loss=i.get('Loss') or '', Mz=float(i['Mz'])) for i in row['Ions']]
            records.setdefault(row['Id'], {})[str(row['Sites'])] = dict(
                sequence=row['Sequence'], charge=int(row['Charge']), ions=ions)
    return records


def peptide_from_annotation(row, annotations):
    legal = set(str(row.candidate_sites).split(';'))
    ions = annotations.get(row.spectrum_id, {})
    missing = legal - set(ions)
    if missing:
        raise RuntimeError(f'{row.psm_id} missing annotated candidates {sorted(missing)}')
    for site in legal:
        rec = ions[site]
        if rec['sequence'] != row.peptide_sequence or rec['charge'] != int(row.charge):
            raise RuntimeError(f'{row.psm_id} annotation identity mismatch')
    return dict(sequence=row.peptide_sequence, charge=int(row.charge),
                sites={site: ions[site]['ions'] for site in legal})


def load_flr(dataset):
    manifest = pd.read_csv(DEV / f'{dataset}candidate_manifest.tsv', sep='\t', dtype=str)
    matrices = np.load(DEV / f'{dataset}candidate_spectra.npz', allow_pickle=True)['prediction']
    return dict(zip(zip(manifest.psm_id, manifest.candidate_sites), matrices))


def feature_row_meta(row):
    meta = dict(dataset=row.dataset, psm_id=row.psm_id, true_position=str(row.true_position),
                leakage_cluster=row.leakage_cluster, group=row.group, partition=row.partition)
    if hasattr(row, 'fold'):
        meta['fold'] = int(row.fold)
    return meta


def build_one(row, query, peptide, kernel, providers, flr, cache, p_terms):
    theory = recover_t(query, peptide).assign(psm_id=row.psm_id)
    record = type('Record', (), dict(
        candidate_sites=row.candidate_sites, peptide_sequence=row.peptide_sequence,
        other_modifications=row.other_modifications, charge=int(row.charge), psm_id=row.psm_id))()
    predicted = pd.DataFrame(reassemble(kernel, record, query, providers['ms'], providers['p3'], flr, cache))
    predicted['site'] = predicted.site.astype(str)
    theory['site'] = theory.site.astype(str)
    merged = theory.merge(predicted, on=['psm_id', 'site'], validate='one_to_one')
    for column in p_terms:
        if column not in merged:
            merged[column] = 0.0
    merged[p_terms] = merged[p_terms].fillna(0).astype(float)
    meta = feature_row_meta(row)
    for key, value in meta.items():
        merged[key] = value
    return merged


def validate(kernel, blocks, payload):
    parts = pd.read_csv(DEV / 'partitions.csv', dtype={'candidate_sites': str, 'true_position': str})
    parts['charge'] = parts.psm_id.map(lambda pid: payload[pid]['charge'])
    archived = pd.read_parquet(ARCHIVE / 'source_feature_definitions/candidate_features.parquet')
    t_terms = blocks['T'] + blocks['MT']
    p_terms = blocks['P_mass'] + blocks['P_intensity'] + blocks['MP']
    checked = 0
    for dataset, group in parts.groupby('dataset'):
        sample = group.sample(n=24, random_state=19)
        providers = {
            'ms': load_ms(sorted(DEV.glob(f'{dataset}*ions.json'))),
            'p3': load_p3([DEV / f'{dataset}.txt'], kernel['mapping']),
        }
        flr = load_flr(dataset)
        cache = {}
        jobs = {}
        for row in sample.itertuples(index=False):
            jobs.setdefault(payload[row.psm_id]['source_xml'], set()).add(row.spectrum_id)
        annotations = {}
        for xml, ids in jobs.items():
            annotations.update(annotate(Path(xml), ids))
        queries = {}
        for xml in jobs:
            queries.update(xml_queries(Path(xml)))
        for row in sample.itertuples(index=False):
            query = queries[row.spectrum_id]
            archived_query = np.asarray(payload[row.psm_id]['query'])
            assert np.array_equal(query, archived_query), row.psm_id
            peptide = peptide_from_annotation(row, annotations)
            for site, ions in payload[row.psm_id]['sites'].items():
                mine = {(i['Series'], i['Ordinal'], i['Charge'], i['Loss']): i['Mz'] for i in peptide['sites'][site]}
                old = {(i['Series'], int(i['Ordinal']), int(i['Charge']), i.get('Loss') or ''): float(i['Mz']) for i in ions}
                assert mine == old, row.psm_id
            built = build_one(row, query, peptide, kernel, providers, flr, cache, p_terms)
            built = built.set_index('site').sort_index()
            old = archived[archived.psm_id.eq(row.psm_id)].set_index('site').sort_index()
            np.testing.assert_allclose(built[t_terms], old[t_terms], atol=1e-12, rtol=0)
            np.testing.assert_allclose(built[p_terms], old[p_terms], atol=1e-12, rtol=0)
            checked += 1
        print(dataset, 'validated', len(sample), flush=True)
    return checked


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    blocks = json.loads((ARCHIVE / 'source_feature_definitions/blocks.json').read_text())
    p_terms = blocks['P_mass'] + blocks['P_intensity'] + blocks['MP']
    t_terms = blocks['T'] + blocks['MT']
    kernel = load_kernel()
    payload = pickle.load((DEV / 'payload.pkl').open('rb'))
    checked = validate(kernel, blocks, payload)
    print('archived feature validation', checked, flush=True)

    cohort = pd.read_parquet(W / 'inputs/cohort.parquet')
    added = pd.read_parquet(W / 'inputs/added_psms.parquet')
    needed = ['fold', 'partition', 'group', 'leakage_cluster', 'true_position']
    missing_meta = [column for column in needed if column not in added.columns]
    if missing_meta:
        added = added.merge(cohort[['dataset', 'psm_id', *missing_meta]], on=['dataset', 'psm_id'], validate='1:1')
    assert added.psm_id.isin(set(cohort.psm_id)).all()
    xml_index = index_xml(['PXD000138', 'PXD031171'])
    missing = sorted(set(added.spectrum_id) - set(xml_index))
    assert not missing, missing[:5]
    jobs = {}
    for row in added.itertuples(index=False):
        jobs.setdefault(xml_index[row.spectrum_id], set()).add(row.spectrum_id)
    print('annotation jobs', len(jobs), flush=True)
    annotations = {}
    queries = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        exported = list(pool.map(lambda item: (item[0], annotate(item[0], item[1])), jobs.items()))
    for xml, records in exported:
        annotations.update(records)
        queries.update({sid: query for sid, query in xml_queries(xml).items() if sid in jobs[xml]})
    print('annotated spectra', len(annotations), flush=True)

    frames = []
    coverage = []
    for dataset, group in added.groupby('dataset', sort=True):
        providers = {
            'ms': load_ms(sorted(DEV.glob(f'{dataset}*ions.json'))),
            'p3': load_p3([DEV / f'{dataset}.txt'], kernel['mapping']),
        }
        flr = load_flr(dataset)
        cache = {}
        for row in group.itertuples(index=False):
            query = queries[row.spectrum_id]
            peptide = peptide_from_annotation(row, annotations)
            built = build_one(row, query, peptide, kernel, providers, flr, cache, p_terms)
            frames.append(built)
            coverage.append(dict(
                dataset=dataset, psm_id=row.psm_id,
                p3_valid=bool(built.P_p3_valid.all()) if 'P_p3_valid' in built else False,
                flr_valid=bool(built.P_flr_valid.all()) if 'P_flr_valid' in built else False,
                ms_valid=bool(built.P_ms_valid.all()) if 'P_ms_valid' in built else False,
                flr_in_manifest=all((row.psm_id, site) in flr for site in str(row.candidate_sites).split(';'))))
        print(dataset, 'features', len(group), flush=True)
    features = pd.concat(frames, ignore_index=True)
    assert not features.duplicated([K, 'site']).any()
    assert features.groupby(K).site.nunique().eq(
        added.set_index(K).candidate_sites.str.split(';').str.len()).all()
    used = t_terms + p_terms
    assert np.isfinite(features[used].to_numpy(float)).all()
    features.to_parquet(W / 'inputs/added_candidate_features.parquet', index=False)
    audit = pd.DataFrame(coverage)
    audit.to_csv(W / 'inputs/added_prediction_coverage.tsv', sep='\t', index=False)
    summary = dict(
        validated_archived_psms=checked,
        added_psms=int(added.psm_id.nunique()),
        added_candidates=int(len(features)),
        prediction_valid=audit.groupby('dataset')[['p3_valid', 'flr_valid', 'ms_valid', 'flr_in_manifest']].mean()
        .rename_axis('dataset').reset_index().to_dict(orient='records'),
    )
    (W / 'inputs/feature_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
