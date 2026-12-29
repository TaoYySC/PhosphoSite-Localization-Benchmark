"""Recover original identification confidence by exact physical PSM and chemistry."""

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

import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import requests

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT, read_tsv, save, js
BASE=ROOT/'results/nine_method_benchmark/unified_rerun_v1'
OUT=BASE/'result_repairs_v3/source_confidence'
csv.field_size_limit(64*1024*1024)


def fetch(record):
    existing=ROOT/'data/PXD007058/ground_truth/literature_round2/originals'/record['filename']
    p=existing if existing.exists() else OUT/'originals/PXD007058'/record['filename']
    if not p.exists():
        url=record['download_url'].replace('ftp://','https://')
        response=requests.get(url,timeout=(10,40));response.raise_for_status()
        data=response.content
        if len(data)!=int(record['file_size']) or hashlib.sha1(data).hexdigest()!=record['checksum']:
            raise ValueError('Original archive size/checksum mismatch: '+url)
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    if hashlib.sha1(p.read_bytes()).hexdigest()!=record['checksum']:
        raise ValueError('Local original archive checksum mismatch: '+str(p))
    return p


def modifications(sequence,text):
    mods=[];phospho=0;pos=0;i=0
    while i<len(text):
        char=text[i]
        if char.isupper():pos+=1;i+=1;continue
        if char=='(':
            j=i+1;depth=1
            while j<len(text) and depth:
                if text[j]=='(':depth+=1
                elif text[j]==')':depth-=1
                j+=1
            token=text[i+1:j-1]
            if token in {'ph','Phospho (STY)'}:phospho+=1
            elif token in {'ox','Oxidation (M)'}:mods.append((pos,round(15.994915,4)))
            elif token in {'ac','Acetyl (Protein N-term)'}:mods.append((0,round(42.010565,4)))
            elif token in {'de','Deamidation (NQ)'}:mods.append((pos,round(.984016,4)))
            else:return None,None
            i=j;continue
        i+=1
    if pos!=len(sequence):return None,None
    mods.extend((i,round(57.021464,4)) for i,c in enumerate(sequence,1) if c=='C')
    return tuple(sorted(mods)),phospho


def recover(dataset,sources):
    inputs=read_tsv(BASE/'frozen_inputs'/dataset/'benchmark_psm.tsv')
    keys={(r['run_id'],r['native_scan'],r['charge'],r['peptide_sequence']):r for r in inputs}
    found={};issues=[]
    for source,member in sources:
        if member:
            archive=zipfile.ZipFile(source)
            assert 'Fixed modifications\tCarbamidomethyl (C)' in archive.read('txt/parameters.txt').decode()
            handle=io.TextIOWrapper(archive.open(member))
        else:
            receipt=json.loads(source.with_name(source.name+'.receipt.json').read_text())
            assert receipt['complete'] and source.stat().st_size==receipt['bytes']
            assert 'Fixed modifications\tCarbamidomethyl (C)' in (ROOT/'data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members/parameters.txt').read_text()
            handle=source.open()
        with handle:
            for number,row in enumerate(csv.DictReader(handle,delimiter='\t'),2):
                target=keys.get((row['Raw file'],row['Scan number'],row['Charge'],row['Sequence']))
                if not target or row.get('Reverse')=='+':continue
                mods,phospho=modifications(row['Sequence'],row['Modified sequence'])
                expected=tuple(sorted((int(m['position']),round(float(m['mass_delta']),4)) for m in json.loads(target['other_modifications'])))
                if phospho!=int(target['n_phospho']) or mods!=expected:
                    issues.append(dict(dataset=dataset,psm_id=target['psm_id'],source=str(source),source_row=number,reason='NONPHOSPHO_CHEMISTRY_OR_PHOSPHATE_COUNT_MISMATCH'));continue
                pep=float(row['PEP'])
                if not 0<=pep<=1:continue
                recovered=dict(dataset=dataset,psm_id=target['psm_id'],identification_pep=pep,
                    native_probability=1-pep,source=str(source),archive_member=member or '',source_row=number,
                    original_raw=row['Raw file'],original_scan=row['Scan number'],original_charge=row['Charge'],
                    sequence=row['Sequence'],modification_signature=json.dumps(mods),
                    truth_or_localization_probability_used=False)
                previous=found.get(target['psm_id'])
                if previous is None or pep<previous['identification_pep']:found[target['psm_id']]=recovered
        print(dataset,str(source),'matched',len(found),flush=True)
    save(OUT/(dataset+'.tsv'),list(found.values()))
    save(OUT/(dataset+'_unmatched.tsv'),[dict(dataset=dataset,psm_id=r['psm_id'],reason='NO_EXACT_ORIGINAL_PSM_CONFIDENCE_MATCH') for r in inputs if r['psm_id'] not in found])
    save(OUT/(dataset+'_chemistry_mismatches.tsv'),issues)
    return dict(dataset=dataset,input_psms=len(inputs),recovered_confidence_psms=len(found))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    inventory=read_tsv(ROOT/'data/PXD007058/metadata/repository_files.complete.tsv')
    wanted=[r for r in inventory if 'HCDOT' in r['filename'] and r['filename'].endswith('_txt.zip')]
    archives=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        tasks={pool.submit(fetch,r):r for r in wanted}
        for future in concurrent.futures.as_completed(tasks):
            try:archives.append(future.result())
            except Exception as exc:errors.append(dict(file=tasks[future]['filename'],error=repr(exc)))
    result=[recover('PXD007058',[(p,'txt/msms.txt') for p in archives]),
        recover('PXD008707',[(ROOT/'tools/synthetic_dda_mapping_validation/resolution_round4/originals/PXD008707/txt/msms.txt',None)])]
    js(OUT/'recovery_summary.json',dict(datasets=result,download_errors=errors,
        rules='Exact RAW, scan, charge, sequence, phosphate count and nonphosphorylation chemistry; observed PEP only; no truth or localization score used'))
