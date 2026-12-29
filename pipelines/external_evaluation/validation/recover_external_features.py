"""Recover the frozen theoretical feature block from external spectra and native fragment ladders."""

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
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

from pipelines.external_evaluation.validation.freeze_external_model import ARCHIVE, DEV, FIG1, K, MAIN, OUT, ROOT, S, np, pd, table
import sys
sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.integration_features import FAMILIES, presence, support_stats

HIST = ROOT / 'results/relocalization_v2/e13_orthogonal_matrix/Figure3_Orthogonal_TenDataset/v20261204_171513'
CACHE = OUT / 'fragment_cache'
EXPORTER = ROOT / 'results/relocalization_v2/e20_native_receivers/build/phosphors/ExportAnnotated.exe'
VARIANTS = CODE / 'src/phosloc/fragment_variants.py'
_spec = importlib.util.spec_from_file_location('archived_variants', VARIANTS)
_variant = importlib.util.module_from_spec(_spec)
_variant.np = np
_spec.loader.exec_module(_variant)
SCHEMES = ['StandardBY', 'HighCharge_PTM', 'Phosphate_ST', 'AIons_PTM', 'WaterNL_Andromeda', 'AmmoniaNL_Andromeda']


def recover_t(query, peptide):
    peaks = query[np.argsort(query[:,0], kind='stable')].astype(float)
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
            existing = {round(float(i['Mz']),6) for i in original}
            additional.extend((j,mz) for mz in sorted({round(float(i['Mz']),6) for i in choice[scheme]
                                                       if _variant.identity(i) not in old_ids} - existing))
        ix = np.array([j for j,_ in additional], int)
        masses = np.array([mz for _,mz in additional], float)
        mask = presence(x,masses,ix,len(sites))
        total |= mask
        values[f'T_{name}_available'] = np.bincount(ix,minlength=len(sites))
        values[f'T_{name}_weighted'] = support_stats(mask,weights)['specific']
    values.update({f'MT_{k}':v for k,v in support_stats(total,weights).items()})
    return pd.DataFrame({'site':sites, **values})


def xml_records(path):
    spectra = {}
    for _, item in ET.iterparse(path, events=('end',)):
        if item.tag == 'Spectrum' and item.attrib.get('Name'):
            text = item.findtext('Peaks') or ''
            if text:
                spectra[item.attrib['Name']] = np.fromstring(text.replace(':',','), sep=',').reshape(-1,2)
            item.clear()
    return spectra


def annotate(job):
    xml, ids, archived = job
    records = {}
    def read_annotations(path):
        with path.open() as fh:
            for line in fh:
                v = json.loads(line)
                if v['Id'] in ids:
                    records.setdefault(v['Id'],{})[str(v['Sites'])] = v
    for file in archived:
        read_annotations(file)
    missing = [sid for sid, sites in ids.items() if set(records.get(sid,{})) != sites]
    if missing:
        token = hashlib.sha256((str(xml) + '\n' + '\n'.join(sorted(missing))).encode()).hexdigest()[:18]
        cache = CACHE/token
        cache.mkdir(exist_ok=True)
        path = cache/'ions.jsonl'
        if not path.is_file():
            (cache/'ids.txt').write_text('\n'.join(sorted(missing))+'\n')
            temporary = cache/'ions.pending.jsonl'
            cmd = ['docker','run','--rm','--pull','never','--network','none','--user',f'{__import__("os").getuid()}:{__import__("os").getgid()}',
                   '-v',f'{ROOT}:{ROOT}:ro','-v',f'{cache}:{cache}:rw','--entrypoint','mono','mono:6.12.0.182',
                   str(EXPORTER),str(xml),str(cache/'ids.txt'),str(temporary)]
            with (cache/'export.log').open('w') as log:
                result = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode == 0 and temporary.exists():
                temporary.replace(path)
        if path.is_file():
            read_annotations(path)
    return xml, records


def main():
    cfg = json.loads((OUT/'frozen_configuration.json').read_text())
    CACHE.mkdir(exist_ok=True)
    meta = pd.read_parquet(FIG1/'plot_data/input_psms.parquet').query('dataset not in @DEV')
    source = pd.read_parquet(FIG1/'plot_data/psm_evaluation.parquet').query("dataset not in @DEV and method == 'PhosphoRS'")
    archive = pd.read_csv(HIST/'audit/theoretical_execution_jobs.csv')
    by_xml = {xml: [Path(work)/'PhosphoRS_annotated.jsonl' for work in g.work if (Path(work)/'PhosphoRS_annotated.jsonl').is_file()]
              for xml,g in archive.groupby('phosphors_xml')}
    receipts, output = [], []
    for dataset, rows in meta.groupby('dataset',sort=False):
        ps = source.loc[source.dataset.eq(dataset)].set_index(K)
        ids = {r.spectrum_id:r for r in rows.itertuples()}
        assert len(ids) == len(rows)
        queries, xml_owners = {}, {}
        paths = sorted({xml for path in ps.native_prediction_source.dropna().unique() if path
                        for xml in Path(path).glob('**/input.xml')})
        for path in paths:
            for sid,q in xml_records(path).items():
                if sid in ids and sid not in queries:
                    queries[sid] = q
                    xml_owners[sid] = path
        jobs = {}
        for sid,path in xml_owners.items():
            jobs.setdefault(path,{})[sid] = set(str(ids[sid].candidate_sites).split(';'))
        with ThreadPoolExecutor(max_workers=6) as pool:
            archives = list(pool.map(annotate, [(path, sites, by_xml.get(str(path), [])) for path,sites in jobs.items()]))
        fragments = {sid: values for _,records in archives for sid,values in records.items()}
        for sid,r in ids.items():
            ions = fragments.get(sid,{})
            legal = set(str(r.candidate_sites).split(';'))
            expected = {(series,i,z,'') for series in ('b','y') for i in range(1,len(r.peptide_sequence)) for z in (1,2)}
            complete = legal == set(ions) and all(
                rec['Sequence'] == r.peptide_sequence and int(rec['Charge']) == r.charge and
                set(map(_variant.identity,rec['Ions'])) == expected and len(rec['Ions']) == len(expected)
                and all(np.isfinite(i['Mz']) and 0 < i['Mz'] < 1e6 for i in rec['Ions']) for rec in ions.values())
            status = 'Available'
            if sid not in queries: status = 'No spectrum in selected PhosphoRS XML'
            elif len(legal) < 2: status = 'Fewer than two legal candidates'
            elif not complete: status = 'Missing or incompatible StandardBY native fragment ladder'
            else:
                peptide = dict(sequence=r.peptide_sequence, charge=r.charge, sites={site:v['Ions'] for site,v in ions.items()})
                try:
                    output.append(recover_t(queries[sid],peptide).assign(dataset=dataset, psm_id=r.psm_id))
                except ValueError as exc:
                    status = str(exc)
            receipts.append(dict(dataset=dataset, psm_id=r.psm_id, observed_spectrum=sid in queries,
                                 standardby_ladder=complete, theoretical_features=status=='Available', reason=status,
                                 spectrum_source=str(xml_owners.get(sid,''))))
        print(dataset, pd.DataFrame(receipts).query('dataset == @dataset').reason.value_counts().to_dict(),flush=True)
    table(pd.DataFrame(receipts),'external_feature_audit')
    result = pd.concat(output,ignore_index=True) if output else pd.DataFrame(columns=['dataset',K,'site',*cfg['terms'][1:]])
    assert not result.duplicated([K,'site']).any() and set(cfg['terms'][1:]) <= set(result.columns)
    result.to_parquet(OUT/'external_T_features.parquet',index=False)


if __name__ == '__main__':
    main()
