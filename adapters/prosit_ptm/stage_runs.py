#!/usr/bin/env python3
"""Stage the six Figure 5 datasets for the paper-native Prosit-22PTM run."""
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
from pathlib import Path

import pandas as pd

ROOT = DATA
WORK = DATA / "Figure5_Prosit_Workspace"
DATASETS = ['PXD007058', 'PXD014525', 'PXD028601', 'PXD008707', 'PXD013210', 'PXD000759']


def safe_run(run: str) -> str:
    return run.replace('-', '_')


def link(target: Path, name: Path) -> None:
    if name.is_symlink() or name.exists():
        name.unlink()
    name.symlink_to(target.resolve())


def rewrite_pepxml(source: Path, target: Path, run: str, staged: str) -> None:
    pattern = re.compile(rf'(spectrum=")({re.escape(run)}\.)')
    with source.open(encoding='utf-8') as src, target.open('w', encoding='utf-8') as dst:
        changed = 0
        for line in src:
            updated, n = pattern.subn(rf'\1{staged}.', line)
            changed += n
            dst.write(updated)
    if changed == 0:
        raise RuntimeError(f'no spectrum identifiers rewritten in {source}')


def spectra_path(dataset: str, run: str) -> Path:
    formal = ROOT / f'results/{dataset}/formal/spectra/{run}/{run}.indexed.mzML'
    if formal.exists():
        return formal
    converted = WORK / f'spectra_converted/{dataset}/{run}/{run}.indexed.mzML'
    if converted.exists():
        return converted
    raise FileNotFoundError(formal)


def stage(dataset: str) -> Path:
    out = WORK / 'runs' / dataset
    pep_out = out / 'pepxml'
    spec_out = out / 'spectra'
    pep_out.mkdir(parents=True, exist_ok=True)
    spec_out.mkdir(parents=True, exist_ok=True)
    pep_dir = ROOT / f'results/{dataset}/formal/unified_search/formal/primary/runs'
    runs = sorted(p.name[: -len('.primary.pepXML')] for p in pep_dir.glob('*.primary.pepXML'))
    mapping = []
    for run in runs:
        staged = 'run_' + safe_run(run)
        pepxml = pep_dir / f'{run}.primary.pepXML'
        mzml = spectra_path(dataset, run)
        rewrite_pepxml(pepxml, pep_out / f'{staged}.primary.pepXML', run, staged)
        link(mzml, spec_out / f'{staged}.mzML')
        mapping.append({'dataset': dataset, 'run_id': run, 'staged_run': staged, 'mzml': str(mzml.resolve())})
    config = {
        'type': 'Rescoring',
        'tag': '',
        'inputs': {
            'search_results': str(pep_out),
            'search_results_type': 'MSFragger',
            'spectra': str(spec_out),
            'spectra_type': 'mzml',
            'instrument_type': 'QE',
        },
        'output': str(out / 'output'),
        'models': {'intensity': 'Prosit_2025_intensity_22PTM', 'irt': 'Prosit_2025_irt_22PTM'},
        'prediction_server': 'koina.wilhelmlab.org:443',
        'ssl': True,
        'numThreads': 16,
        'fdr_estimation_method': 'percolator',
        'regressionMethod': 'spline',
        'allFeatures': True,
        'massTolerance': 20,
        'unitMassTolerance': 'ppm',
        'ptm_localization': True,
        'ptm_fdr_control': False,
        'ptmLocalizationOptions': {'ptms': {'21': ['S', 'T', 'Y']}, 'neutral_loss': True},
    }
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    pd.DataFrame(mapping).to_csv(out / 'run_map.tsv', sep='\t', index=False)
    print(dataset, 'staged', len(mapping))
    return out


def main() -> None:
    for dataset in DATASETS:
        stage(dataset)


if __name__ == '__main__':
    main()
