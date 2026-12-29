#!/usr/bin/env python3
"""Stratify the ten-method Figure 5 outcomes by the archived G2/G3 definitions."""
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

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = DATA
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / 'pipelines/external_evaluation/validation'))
spec = importlib.util.spec_from_file_location('extended', CODE / 'pipelines/external_evaluation/validation/analyze_external_predictions.py')
extended = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extended)

DATASETS = ['PXD007058', 'PXD014525', 'PXD028601', 'PXD008707', 'PXD013210', 'PXD000759']


def main() -> None:
    data = pd.read_parquet(WORK / 'evaluation/paired_psm_outcomes.parquet')
    groups = extended.assign_groups(data)
    data = data.merge(groups[['psm_id', 'group']], on='psm_id', validate='many_to_one')
    data['original'] = data.Original_correct.astype(int)
    data['enhanced'] = data.Enhanced_correct.astype(int)
    data['value'] = data.enhanced - data.original
    stratified = extended.summary(data, ['method', 'strategy', 'group'], 'gain', DATASETS)
    composition = groups.groupby(['dataset', 'group']).agg(n=('psm_id', 'size'), families=('family', 'nunique')).reset_index()
    composition['sparse'] = composition.n.gt(0) & (composition.n.lt(30) | composition.families.lt(5))
    out = WORK / 'evaluation'
    stratified.to_csv(out / 'information_condition_accuracy.tsv', sep='\t', index=False)
    composition.to_csv(out / 'information_group_coverage.tsv', sep='\t', index=False)
    print(stratified[stratified.method.eq('Prosit-PTM') & stratified.group.isin(['G2', 'G3'])
                     & stratified.dataset.isin(DATASETS)]
          [['dataset', 'group', 'strategy', 'n', 'estimate']].head(12).to_string(index=False))


if __name__ == '__main__':
    main()
