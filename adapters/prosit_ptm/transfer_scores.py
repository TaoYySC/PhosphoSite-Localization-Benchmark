#!/usr/bin/env python3
"""Score the localization candidates of a low-decoy dataset with localization weights averaged over other datasets.

Percolator cannot train the localization model on a dataset with too few decoys. The scoring step of the paper
workflow (percolator --static with averaged, sign-constrained weights, unique ExpMass per candidate) is reused
unchanged, with the weights taken as the mean of the averaged weights of the datasets whose training succeeded.

usage: transfer_scores.py TARGET_DATASET SOURCE_DATASET [SOURCE_DATASET ...]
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

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = DATA
WORK = DATA / "Figure5_Prosit_Workspace"
os.environ['PATH'] = f"{ROOT / 'tools/percolator_docker'}:{os.environ['PATH']}"
sys.path.insert(0, str(ROOT / 'tools/oktoberfest_paper_3e0ddcc'))

from oktoberfest.rescore import rescore_with_percolator  # noqa: E402
from oktoberfest.rescore.localization import LOCALIZATION_FEATURES, _constrain_weights  # noqa: E402


def read_weights(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Feature names, normalized and raw weights; percolator scores with the raw weights (last entry: intercept)."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith('#')]
    return lines[0].split('\t'), np.array(lines[1].split('\t'), dtype=float), np.array(lines[2].split('\t'), dtype=float)


def main(target: str, sources: list[str]) -> None:
    percolator_dir = WORK / 'runs' / target / 'output/results/percolator'
    names, normalized, raw = None, [], []
    for source in sources:
        source_names, source_normalized, source_raw = read_weights(
            WORK / 'runs' / source / 'output/results/percolator/localize_scores/averaged.weights.csv')
        if names is None:
            names = source_names
        assert source_names == names, f'feature lists differ for {source}'
        normalized.append(source_normalized)
        raw.append(source_raw)
    mean_normalized, mean_raw = np.mean(normalized, axis=0), np.mean(raw, axis=0)
    score_dir = percolator_dir / 'localize_scores'
    score_dir.mkdir(parents=True, exist_ok=True)
    averaged = score_dir / 'averaged.weights.csv'
    averaged.write_text('\n'.join(['\t'.join(names), '\t'.join(map(str, mean_normalized)), '\t'.join(map(str, mean_raw))]) + '\n')
    constrained = score_dir / 'constrained.weights.csv'
    _constrain_weights(averaged, constrained)

    candidates = pd.read_csv(percolator_dir / 'rescore.tab', sep='\t')
    candidates = candidates[candidates.Peptide.str.contains('UNIMOD:21')]
    columns = (['SpecId', 'Label', 'ScanNr', 'filename', 'ExpMass']
               + [feature for feature in LOCALIZATION_FEATURES if feature in candidates.columns]
               + ['Peptide', 'Proteins'])
    candidates = candidates[columns].copy()
    order = candidates.spectral_angle.sort_values(ascending=False, kind='mergesort').index
    candidates = candidates.loc[order]
    candidates['ExpMass'] = np.arange(1, len(candidates) + 1)
    candidates.to_csv(score_dir / 'rescore.tab', sep='\t', index=False)
    rescore_with_percolator(input_file=score_dir / 'rescore.tab', output_folder=score_dir, init_weights=constrained)
    scored = pd.read_csv(score_dir / 'rescore.percolator.psms.txt', sep='\t')
    print(target, 'candidates', len(candidates), 'scored', len(scored), 'sources', sources)
    (score_dir / 'TRANSFERRED_WEIGHTS').write_text('\n'.join(sources) + '\n')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
