#!/usr/bin/env python3
"""Map paper-native Prosit localization scores onto the Figure 5 cohort."""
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

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = DATA
WORK = DATA / "Figure5_Prosit_Workspace"
DATASETS = ['PXD007058', 'PXD014525', 'PXD028601', 'PXD008707', 'PXD013210', 'PXD000759']


def phospho_sites(modified: str) -> list[int]:
    sequence = str(modified).strip('_.')
    residue, sites, index = 0, [], 0
    while index < len(sequence):
        if sequence.startswith('[UNIMOD:21]', index):
            sites.append(residue)
            index += len('[UNIMOD:21]')
        elif sequence[index] == '[':
            index = sequence.find(']', index) + 1
        else:
            if sequence[index].isalpha() and sequence[index].isupper():
                residue += 1
            index += 1
    return sites


def cohort() -> pd.DataFrame:
    inputs = pd.read_parquet(ROOT / 'results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet')
    t_features = pd.read_parquet(ROOT / 'Figure5_Final/external_T_features.parquet', columns=['dataset', 'psm_id'])
    p_features = pd.read_parquet(ROOT / 'Figure5_Reproducibility/external_P_features.parquet', columns=['psm_id'])
    ids = t_features.drop_duplicates(['dataset', 'psm_id'])
    ids = ids[ids.psm_id.isin(set(p_features.psm_id)) & ids.dataset.isin(DATASETS)]
    frame = ids.merge(inputs, on=['dataset', 'psm_id'], validate='one_to_one')
    if frame.empty:
        raise RuntimeError('Figure 5 Prosit score cohort is empty')
    return frame


def run_dir(dataset: str) -> Path:
    union = WORK / 'runs' / f'{dataset}_union'
    return union if (union / 'output/results/percolator/localize_scores/rescore.percolator.psms.txt').exists() else WORK / 'runs' / dataset


def load_isoforms(dataset: str) -> pd.DataFrame:
    path = run_dir(dataset) / 'output/results/percolator/localize_scores/rescore.percolator.psms.txt'
    iso = pd.read_csv(path, sep='\t')
    iso = iso[~iso.PSMId.str.contains('decoy', case=False)].copy()
    iso['scan'] = iso.PSMId.str.extract(r'-(\d+)-', expand=False).astype(int)
    iso['sequence'] = iso.peptide.map(lambda peptide: re.sub(r'\[.*?\]', '', str(peptide).strip('_.')))
    iso['sites'] = iso.peptide.map(phospho_sites)
    iso = iso[iso.sites.map(len).eq(1)].copy()
    iso['site'] = iso.sites.map(lambda sites: str(sites[0]))
    iso['native_score'] = pd.to_numeric(iso.score, errors='coerce')
    return iso


def main() -> None:
    frame = cohort()
    rows = []
    coverage = []
    selected = sys.argv[1:] or DATASETS
    for dataset, local in frame.groupby('dataset', sort=False):
        if dataset not in selected:
            continue
        run_map = pd.read_csv(WORK / 'runs' / dataset / 'run_map.tsv', sep='\t')
        local = local.merge(run_map[['run_id', 'staged_run']], on='run_id', validate='many_to_one')
        iso = load_isoforms(dataset)
        missing = []
        for record in local.itertuples():
            group = iso[iso.filename.eq(record.staged_run) & iso.scan.eq(int(record.native_scan))
                        & iso.sequence.eq(record.peptide_sequence)]
            needed = set(str(record.candidate_sites).split(';'))
            chosen = group[group.site.isin(needed)].sort_values('native_score', ascending=False).drop_duplicates('site')
            if set(chosen.site) != needed or chosen.native_score.isna().any():
                missing.append(record.psm_id)
                continue
            rows.append(chosen.assign(psm_id=record.psm_id, dataset=dataset)[['psm_id', 'dataset', 'site', 'native_score']])
        coverage.append({'dataset': dataset, 'cohort': len(local), 'scored': len(local) - len(missing),
                         'missing': len(missing)})
        if missing:
            pd.Series(missing, name='psm_id').to_csv(WORK / f'missing_{dataset}.txt', index=False)
    scores = pd.concat(rows, ignore_index=True)
    assert not scores.duplicated(['psm_id', 'site']).any()
    if selected == DATASETS:
        scores.to_parquet(WORK / 'prosit_candidate_scores.parquet', index=False)
    report = pd.DataFrame(coverage)
    report.to_csv(WORK / 'prosit_score_coverage.tsv', sep='\t', index=False)
    print(report.to_string(index=False))
    if report.missing.sum():
        raise SystemExit('Prosit scores do not cover the Figure 5 cohort')


if __name__ == '__main__':
    main()
