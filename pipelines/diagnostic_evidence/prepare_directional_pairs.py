"""Prepare Figure 2D peak evidence and a shifted-coordinate background control."""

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

from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

OUT = DATA / "results/pairwise_diagnostic_information_v1/figure2_def"
BASE = OUT.parent
RESULTS = BASE.parent
STAGE = RESULTS / 'shared_failure_analysis'
FULL = STAGE / '04_spectral_evidence/full'
SHIFTS = (-0.7, -0.5, -0.3, 0.3, 0.5, 0.7)
TOLERANCE = 0.02
PAIR_KEY = ['psm_id', 'isomer_pair_id']


def prepare_evidence():
    truth = pd.read_csv(BASE / 'truth_pairwise_T_O.tsv.gz', sep='\t', dtype={'truth': str, 'alternative': str})
    spectra = pd.read_csv(FULL / 'experimental_psm_features.tsv', sep='\t', usecols=[
        'psm_id', 'raw_file', 'scan_number', 'eligible_peak_total_intensity'])
    matches = pd.read_csv(FULL / 'experimental_sdi_matches.tsv.gz', sep='\t', usecols=[
        *PAIR_KEY, 'phosphate_positions', 'experimental_peak_index', 'matched_intensity',
        'mass_error_da', 'mass_error_ppm', 'ambiguity_status'], dtype={'phosphate_positions': str})
    accepted = matches.loc[matches['ambiguity_status'].eq('unique')].merge(
        truth[['dataset', *PAIR_KEY, 'truth', 'alternative']], on=PAIR_KEY, validate='m:1')
    assert not accepted.duplicated(PAIR_KEY + ['experimental_peak_index']).any()
    accepted['side'] = np.where(accepted['phosphate_positions'].eq(accepted['truth']), 'True', 'Alternative')
    accepted = accepted.merge(spectra, on='psm_id', validate='m:1')
    accepted['peak_percent_TIC'] = 100 * accepted['matched_intensity'] / accepted['eligible_peak_total_intensity']
    assert accepted['peak_percent_TIC'].between(0, 100).all()
    by_side = accepted.groupby([*PAIR_KEY, 'side'])['peak_percent_TIC'].sum().unstack(fill_value=0)
    directional = truth.join(by_side, on=PAIR_KEY).fillna({'True': 0., 'Alternative': 0.}).rename(
        columns={'True': 'truth_percent_TIC', 'Alternative': 'alternative_percent_TIC'})
    assert directional['truth_percent_TIC'].gt(0).eq(directional['O_truth'].gt(0)).all()
    assert directional['alternative_percent_TIC'].gt(0).eq(directional['O_alternative'].gt(0)).all()
    assert (directional['truth_percent_TIC'] + directional['alternative_percent_TIC']).le(100.00001).all()
    accepted.to_parquet(OUT / 'D1_D2_observed_peaks.parquet', compression='zstd', index=False)
    directional.to_parquet(OUT / 'D3_directional_pairs.parquet', compression='zstd', index=False)
    return directional, spectra


def sample_controls(directional, spectra):
    # Fixed PSM and pair sampling using identifiers only, among pairs with theory coordinates.
    sampled = directional.loc[directional['T'].gt(0), ['dataset', *PAIR_KEY]].copy()
    sampled['order'] = [sha256(f'figure2d|{psm}|{pair}'.encode()).hexdigest()
                        for psm, pair in zip(sampled['psm_id'], sampled['isomer_pair_id'])]
    sampled = (sampled.sort_values('order').drop_duplicates('psm_id')
               .groupby('dataset', sort=False).head(600).merge(spectra, on='psm_id', validate='1:1'))
    wanted = set(sampled['isomer_pair_id'])
    templates = []
    for chunk in pd.read_csv(STAGE / '03_theoretical_features/theoretical_site_determining_ions.tsv.gz',
                             sep='\t', usecols=['isomer_pair_id', 'theoretical_mz'], chunksize=500_000):
        templates.append(chunk.loc[chunk['isomer_pair_id'].isin(wanted)])
    templates = {key: np.unique(group['theoretical_mz'].to_numpy())
                 for key, group in pd.concat(templates).groupby('isomer_pair_id')}
    assert wanted == set(templates)
    control_rows = []
    for (dataset, raw), group in sampled.groupby(['dataset', 'raw_file']):
        run = Path(raw).stem
        formal = RESULTS / dataset / 'formal'
        index_path = formal / 'sdi/data/mgf_index' / f'{run}.parquet'
        index = pd.read_parquet(index_path, columns=['scan_number', 'offset', 'end_offset']).set_index('scan_number', verify_integrity=True)
        mgf = formal / 'spectra' / run / f'{run}.mgf'
        meta = json.loads(index_path.with_suffix('.json').read_text())
        assert (meta['size'], meta['mtime_ns']) == (mgf.stat().st_size, mgf.stat().st_mtime_ns)
        with mgf.open('rb') as handle:
            for row in group.itertuples(index=False):
                loc = index.loc[row.scan_number]
                handle.seek(int(loc.offset))
                blob = handle.read(int(loc.end_offset - loc.offset)).decode()
                assert f'SCANS={row.scan_number}' in blob.splitlines()
                peaks = np.asarray([tuple(map(float, line.split()[:2])) for line in blob.splitlines()
                                    if line and line[0] in '0123456789+-.'])
                valid = np.isfinite(peaks).all(axis=1) & (peaks > 0).all(axis=1)
                mz = np.unique(peaks[valid, 0])
                theory = templates[row.isomer_pair_id]
                # Same reference coordinate set for each shift, accounting for spectrum boundaries.
                in_range = (theory - max(SHIFTS) - TOLERANCE >= mz[0]) & (theory + max(SHIFTS) + TOLERANCE <= mz[-1])
                theory = theory[in_range]
                for shift in (0., *SHIFTS):
                    targets = theory + shift
                    left = np.searchsorted(mz, targets - TOLERANCE, side='left')
                    right = np.searchsorted(mz, targets + TOLERANCE, side='right')
                    control_rows.append((dataset, row.psm_id, row.isomer_pair_id, shift, len(theory), int((right > left).sum())))
    control = pd.DataFrame(control_rows, columns=['dataset', *PAIR_KEY, 'shift_da', 'eligible_coordinates', 'matched_coordinates'])
    assert len(control) == len(sampled) * (1 + len(SHIFTS))
    control.to_csv(OUT / 'D2_shifted_coordinate_control.tsv.gz', sep='\t', index=False)
    summary = control.groupby(['dataset', 'shift_da']).agg(
        n_psms=('psm_id', 'size'), eligible=('eligible_coordinates', 'sum'), hits=('matched_coordinates', 'sum')).reset_index()
    summary['hit_percent'] = 100 * summary['hits'] / summary['eligible']
    summary.to_csv(OUT / 'D2_background_summary.tsv', sep='\t', index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    sample_controls(*prepare_evidence())
