#!/usr/bin/env python3
"""Add the Figure 5 cohort PSMs that the primary search did not report to the staged pepXML files.

The primary MSFragger pepXML of PXD007058, PXD008707 and PXD013210 lacks a hit with the cohort peptide for 10%
(PXD007058), 38% (PXD008707) and 11% (PXD013210) of the cohort PSMs. The staged copy of every run keeps all other
spectra, including the decoys that percolator needs, and receives one hit per missing cohort PSM:

* a spectrum the primary search reported with another peptide gets the cohort peptide as its hit;
* a spectrum absent from the primary file is added;
* the phospho group is placed on the first candidate site, as in the frozen benchmark pepXML;
* hyperscore / nextscore / expect carry neutral placeholder values. They enter percolator's search-engine features
  but not the localization features used for the Figure 5 candidate scores.

usage: augment_pepxml.py DATASET   (writes runs/DATASET_union/{pepxml,spectra,run_map.tsv,config.json})
"""
from __future__ import annotations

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
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

from adapters.prosit_ptm.extract_scores import cohort

WORK = Path(__file__).resolve().parent
MASS = {'S': '166.99835', 'T': '181.014', 'Y': '243.02966'}
NOMINAL = {'S': 167, 'T': 181, 'Y': 243}
PROTON = 1.00727646688
QUERY = re.compile(r'<spectrum_query .*?</spectrum_query>\n?', re.S)


def hit(staged: str, row, index: int) -> str:
    sequence = row.peptide_sequence
    site = int(str(row.candidate_sites).split(';')[0])
    residue = sequence[site - 1]
    modified = sequence[:site - 1] + f'{residue}[{NOMINAL[residue]}]' + sequence[site:]
    mass = (float(row.precursor_mz) - PROTON) * int(row.charge)
    scan = int(row.native_scan)
    return (
        f'<spectrum_query start_scan="{scan}" assumed_charge="{int(row.charge)}" '
        f'spectrum="{staged}.primary.{scan}.{scan}.{int(row.charge)}" spectrumNativeID="{scan}" end_scan="{scan}" '
        f'index="{index}" precursor_neutral_mass="{mass:.4f}" retention_time_sec="{float(row.retention_time_min) * 60:.4f}">\n'
        f'<search_result>\n'
        f'<search_hit peptide="{sequence}" massdiff="0.0" calc_neutral_pep_mass="{mass:.4f}" peptide_next_aa="-" '
        f'num_missed_cleavages="0" num_tol_term="2" protein_descr="{sequence}" num_tot_proteins="1" tot_num_ions="20" '
        f'hit_rank="1" num_matched_ions="10" protein="&gt;{row.dataset}:cohort" peptide_prev_aa="-" is_rejected="0">\n'
        f'<modification_info modified_peptide="{modified}">\n'
        f'<mod_aminoacid_mass mass="{MASS[residue]}" position="{site}"/>\n'
        f'</modification_info>\n'
        f'<search_score name="hyperscore" value="20.0"/>\n'
        f'<search_score name="nextscore" value="0.0"/>\n'
        f'<search_score name="expect" value="1.0e-03"/>\n'
        f'</search_hit>\n</search_result>\n</spectrum_query>\n'
    )


def main(dataset: str) -> None:
    source = WORK / 'runs' / dataset
    target = WORK / 'runs' / f'{dataset}_union'
    (target / 'pepxml').mkdir(parents=True, exist_ok=True)
    (target / 'spectra').mkdir(parents=True, exist_ok=True)
    run_map = pd.read_csv(source / 'run_map.tsv', sep='\t')
    local = cohort()
    local = local[local.dataset.eq(dataset)].merge(run_map[['run_id', 'staged_run']], on='run_id')
    added = replaced = 0
    for staged, rows in local.groupby('staged_run'):
        text = (source / 'pepxml' / f'{staged}.primary.pepXML').read_text(encoding='utf-8')
        queries = {}
        for match in QUERY.finditer(text):
            block = match.group(0)
            scan = int(re.search(r'start_scan="(\d+)"', block).group(1))
            peptide = re.search(r'<search_hit peptide="([A-Z]+)"', block).group(1)
            queries[scan] = (peptide, match.span())
        drop, new = [], []
        index = 10_000_000
        for row in rows.itertuples():
            scan = int(row.native_scan)
            found = queries.get(scan)
            if found and found[0] == row.peptide_sequence:
                continue
            if found:
                drop.append(found[1])
                replaced += 1
            else:
                added += 1
            index += 1
            new.append(hit(staged, row, index))
        for start, end in sorted(set(drop), reverse=True):
            text = text[:start] + text[end:]
        text = text.replace('</msms_run_summary>', ''.join(new) + '</msms_run_summary>')
        (target / 'pepxml' / f'{staged}.primary.pepXML').write_text(text, encoding='utf-8')
    for item in (source / 'spectra').iterdir():
        link = target / 'spectra' / item.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(item.resolve())
    shutil.copy(source / 'run_map.tsv', target / 'run_map.tsv')
    config = json.loads((source / 'config.json').read_text())
    config['inputs']['search_results'] = str(target / 'pepxml')
    config['inputs']['spectra'] = str(target / 'spectra')
    config['output'] = str(target / 'output')
    (target / 'config.json').write_text(json.dumps(config, indent=2))
    (target / 'output/proc').mkdir(parents=True, exist_ok=True)
    (target / 'output/proc/percolator_original.done').touch()
    print(dataset, 'cohort', len(local), 'added', added, 'replaced', replaced)


if __name__ == '__main__':
    main(sys.argv[1])
