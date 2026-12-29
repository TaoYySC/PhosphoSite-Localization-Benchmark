#!/usr/bin/env python3
"""Stage the PXD023665 (U2OS) benchmark PSMs for the paper-native Prosit-22PTM localization run.

The cohort is the 79,867 MaxQuant PSMs of the nine-tool benchmark (all single phospho, MQ search score / PEP).
One MSFragger-style pepXML hit is written per PSM so that the Oktoberfest snapshot of the paper can expand every
phospho site permutation, predict it with Prosit_2025_intensity_22PTM and compute the localization features:

* peptide, charge, precursor m/z and retention time come from the benchmark manifest;
* the phospho group sits on the MaxQuant site (first candidate site if MaxQuant reported an ambiguous group);
* methionine oxidation sites of the MaxQuant PSM are kept (M[147]);
* hyperscore = MaxQuant score, nextscore = score - delta score, expect = PEP.

usage: stage_pxd023665.py   (writes runs/PXD023665/{pepxml,spectra,run_map.tsv,config.json})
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
from phosloc.paths import CODE, DATA as DATA_ROOT

import json
from pathlib import Path

import pandas as pd

ROOT = DATA_ROOT
WORK = DATA_ROOT / "Figure5_Prosit_Workspace"
DATA = ROOT / 'results/PXD023665'
OUT = WORK / 'runs/PXD023665'
MASS = {'S': '166.99835', 'T': '181.014', 'Y': '243.02966', 'M': '147.0354'}
NOMINAL = {'S': 167, 'T': 181, 'Y': 243, 'M': 147}
PROTON = 1.00727646688
TEMPLATE = WORK / 'runs/PXD000759/pepxml/run_lib01_direct.primary.pepXML'


def header_footer(staged: str) -> tuple[str, str]:
    text = TEMPLATE.read_text(encoding='utf-8')
    head = text[: text.index('<spectrum_query ')]
    head = head.replace('lib01_direct.primary', f'{staged}.primary').replace('PXD000759', 'PXD023665')
    return head, '</msms_run_summary>\n</msms_pipeline_analysis>\n'


def query(staged: str, row, index: int) -> str:
    sequence = row.peptide_sequence
    sites = [int(s) for s in str(row.candidate_sites).split(';')]
    engine = [int(s) for s in str(row.engine_phosphosites).replace('nan', '').split(';') if s.strip().isdigit()]
    site = next((s for s in engine if s in sites), sites[0])
    mods = {site: sequence[site - 1]}
    for position in [int(s) for s in str(row.oxidation_sites).split(';') if s.strip().isdigit()]:
        mods[position] = 'M'
        assert sequence[position - 1] == 'M', (row.psm_id, position)
    modified = ''.join(f'{aa}[{NOMINAL[aa]}]' if (i + 1) in mods else aa for i, aa in enumerate(sequence))
    mass = (float(row.precursor_mz) - PROTON) * int(row.charge)
    scan = int(row.native_scan)
    charge = int(row.charge)
    entries = ''.join(f'<mod_aminoacid_mass mass="{MASS[aa]}" position="{pos}"/>\n' for pos, aa in sorted(mods.items()))
    return (
        f'<spectrum_query start_scan="{scan}" assumed_charge="{charge}" '
        f'spectrum="{staged}.primary.{scan}.{scan}.{charge}" spectrumNativeID="{scan}" end_scan="{scan}" '
        f'index="{index}" precursor_neutral_mass="{mass:.4f}" retention_time_sec="{float(row.retention_time_min) * 60:.4f}">\n'
        f'<search_result>\n'
        f'<search_hit peptide="{sequence}" massdiff="0.0" calc_neutral_pep_mass="{mass:.4f}" peptide_next_aa="-" '
        f'num_missed_cleavages="0" num_tol_term="2" protein_descr="{sequence}" num_tot_proteins="1" tot_num_ions="20" '
        f'hit_rank="1" num_matched_ions="10" protein="PXD023665:MQ" peptide_prev_aa="-" is_rejected="0">\n'
        f'<modification_info modified_peptide="{modified}">\n{entries}</modification_info>\n'
        f'<search_score name="hyperscore" value="{float(row.search_score):.4f}"/>\n'
        f'<search_score name="nextscore" value="{max(float(row.search_score) - float(row.delta_score), 0.0):.4f}"/>\n'
        f'<search_score name="expect" value="{max(float(row.pep), 1e-300):.6e}"/>\n'
        f'</search_hit>\n</search_result>\n</spectrum_query>\n'
    )


def main() -> None:
    benchmark = pd.read_table(DATA / 'nine_tools/inference/benchmark_psm.tsv', dtype={'oxidation_sites': str},
                              keep_default_na=False)
    ident = pd.read_table(DATA / 'preprocessing/identifications/normalized_psms.tsv',
                          usecols=['psm_id', 'engine_phosphosites', 'search_score', 'delta_score', 'pep'], low_memory=False)
    frame = benchmark.merge(ident, on='psm_id', validate='one_to_one')
    assert len(frame) == 79867 and frame.n_phospho.eq(1).all()
    (OUT / 'pepxml').mkdir(parents=True, exist_ok=True)
    (OUT / 'spectra').mkdir(parents=True, exist_ok=True)
    mapping = []
    for run, rows in frame.groupby('run_id', sort=True):
        staged = 'run_' + run
        head, foot = header_footer(staged)
        # one hit per spectrum: a scan may carry several benchmark PSMs only if they share peptide and charge
        rows = rows.sort_values(['native_scan', 'search_score'], ascending=[True, False]).drop_duplicates('native_scan')
        dropped = int(frame[frame.run_id.eq(run)].native_scan.duplicated().sum())
        body = ''.join(query(staged, row, 100_000 + i) for i, row in enumerate(rows.itertuples()))
        (OUT / 'pepxml' / f'{staged}.primary.pepXML').write_text(head + body + foot, encoding='utf-8')
        mzml = DATA / f'preprocessing/spectra/{run}/{run}.indexed.mzML'
        assert mzml.exists(), mzml
        link = OUT / 'spectra' / f'{staged}.mzML'
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(mzml.resolve())
        mapping.append({'dataset': 'PXD023665', 'run_id': run, 'staged_run': staged, 'mzml': str(mzml.resolve()),
                        'psms': len(rows), 'duplicate_scans_dropped': dropped})
    config = {
        'type': 'Rescoring', 'tag': '',
        'inputs': {'search_results': str(OUT / 'pepxml'), 'search_results_type': 'MSFragger',
                   'spectra': str(OUT / 'spectra'), 'spectra_type': 'mzml', 'instrument_type': 'QE'},
        'output': str(OUT / 'output'),
        'models': {'intensity': 'Prosit_2025_intensity_22PTM', 'irt': 'Prosit_2025_irt_22PTM'},
        'prediction_server': 'koina.wilhelmlab.org:443', 'ssl': True, 'numThreads': 16,
        'fdr_estimation_method': 'percolator', 'regressionMethod': 'spline', 'allFeatures': True,
        'massTolerance': 20, 'unitMassTolerance': 'ppm', 'ptm_localization': True, 'ptm_fdr_control': False,
        'ptmLocalizationOptions': {'ptms': {'21': ['S', 'T', 'Y']}, 'neutral_loss': True},
    }
    (OUT / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    pd.DataFrame(mapping).to_csv(OUT / 'run_map.tsv', sep='\t', index=False)
    (OUT / 'output/proc').mkdir(parents=True, exist_ok=True)
    # the MaxQuant cohort has no search decoys: the percolator rescoring of the original search scores is skipped
    (OUT / 'output/proc/percolator_original.done').touch()
    print(pd.DataFrame(mapping).to_string(index=False))


if __name__ == '__main__':
    main()
