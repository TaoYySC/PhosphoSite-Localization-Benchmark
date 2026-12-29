#!/usr/bin/env python3
"""Score the localization candidates of a decoy-free dataset with the paper-native localization weights.

The paper workflow trains percolator on the localization features of every dataset with its search decoys and then
scores all candidates with the averaged, sign-constrained weights (percolator --static). A MaxQuant cohort has no
search decoys, so the weights are the mean of the averaged weights of the
sources, and the scoring step is run unchanged. Percolator refuses an input without negatives, so a few copies of
candidate rows are appended with label -1 (`--dummy`, default 0.1% of the rows). Percolator scores with the raw weights (raw weights . features + intercept), so the real candidates keep
the scores they would have without these rows.

usage: score_nodecoy.py PERCOLATOR_DIR OUT_DIR SOURCE_PERCOLATOR_DIR [SOURCE_PERCOLATOR_DIR ...]
       [--drop-real-decoys]   (validation: relabel/remove the real decoys of PERCOLATOR_DIR before scoring)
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

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = DATA
os.environ['PATH'] = f"{ROOT / 'tools/percolator_docker'}:{os.environ['PATH']}"
sys.path.insert(0, str(ROOT / 'tools/oktoberfest_paper_3e0ddcc'))

from oktoberfest.rescore import rescore_with_percolator  # noqa: E402
from oktoberfest.rescore.localization import LOCALIZATION_FEATURES, _constrain_weights  # noqa: E402


def read_weights(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Feature names, normalized and raw weights; percolator scores with the raw weights (last entry: intercept)."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith('#')]
    return (lines[0].split('\t'), np.array(lines[1].split('\t'), dtype=float),
            np.array(lines[2].split('\t'), dtype=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('percolator_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('sources', type=Path, nargs='+')
    parser.add_argument('--dummy', type=float, default=0.001)
    parser.add_argument('--drop-real-decoys', action='store_true')
    args = parser.parse_args()

    names, normalized, raw = None, [], []
    for source in args.sources:
        source_names, source_normalized, source_raw = read_weights(source / 'localize_scores/averaged.weights.csv')
        names = names or source_names
        assert source_names == names, source
        normalized.append(source_normalized)
        raw.append(source_raw)
    # mean of the averaged weights of the sources (the paper averages the weights of the cross validation bins)
    mean_normalized, mean_raw = np.mean(normalized, axis=0), np.mean(raw, axis=0)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    averaged = out / 'averaged.weights.csv'
    averaged.write_text('\n'.join(['\t'.join(names), '\t'.join(map(str, mean_normalized)),
                                   '\t'.join(map(str, mean_raw))]) + '\n')
    constrained = out / 'constrained.weights.csv'
    _constrain_weights(averaged, constrained)

    table = pd.read_csv(args.percolator_dir / 'rescore.tab', sep='\t')
    table = table[table.Peptide.str.contains('UNIMOD:21')]
    columns = (['SpecId', 'Label', 'ScanNr', 'filename', 'ExpMass']
               + [feature for feature in LOCALIZATION_FEATURES if feature in table.columns]
               + ['Peptide', 'Proteins'])
    table = table[columns].copy()
    if args.drop_real_decoys:
        table = table[table.Label.eq(1)].copy()
    assert table.Label.eq(1).all(), 'decoy-free input expected'
    rng = np.random.default_rng(20261223)
    pick = rng.choice(len(table), size=max(20, int(len(table) * args.dummy)), replace=False)
    dummy = table.iloc[pick].copy()
    dummy['SpecId'] = dummy.SpecId + '-dummy_decoy'
    dummy['Label'] = -1
    table = pd.concat([table, dummy], ignore_index=True)
    order = table.spectral_angle.sort_values(ascending=False, kind='mergesort').index
    table = table.loc[order].reset_index(drop=True)
    table['ExpMass'] = np.arange(1, len(table) + 1)
    table.to_csv(out / 'rescore.tab', sep='\t', index=False)
    rescore_with_percolator(input_file=out / 'rescore.tab', output_folder=out, init_weights=constrained)
    scored = pd.read_csv(out / 'rescore.percolator.psms.txt', sep='\t')
    print('candidates', len(table) - len(dummy), 'dummy decoys', len(dummy), 'scored', len(scored),
          'sources', [str(s) for s in args.sources])
    (out / 'TRANSFERRED_WEIGHTS').write_text('\n'.join(str(s) for s in args.sources) + '\n')


if __name__ == '__main__':
    main()
