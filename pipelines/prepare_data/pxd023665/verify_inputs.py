"""Verify the generated prediction package and report partial workflow readiness."""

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
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from pipelines.prepare_data.pxd023665.preprocess import OUTPUT, RUNS, read_tsv, save_json
from pipelines.prepare_data.pxd023665.prepare_phossight import DEFAULT_PACKAGE


def verify(package=DEFAULT_PACKAGE):
    assets = list(read_tsv(package / 'common/run_assets.tsv'))
    if len(assets) != 12 or {a['run_id'] for a in assets} != set(RUNS):
        raise ValueError('package must contain all twelve runs')
    statuses = list(read_tsv(package / 'native/tool_input_status.tsv'))
    if len(statuses) != 72 or len({(r['method'], r['run_id']) for r in statuses}) != 72:
        raise ValueError('expected six distinct tool input records per run')
    details = []
    for asset in assets:
        run = asset['run_id']
        common = package / 'common/runs' / run
        psms = list(read_tsv(common / 'psm_manifest.tsv'))
        candidates = list(read_tsv(common / 'candidate_manifest.tsv'))
        expected_ids = [c['candidate_id'] for c in candidates]
        if len(set(expected_ids)) != len(expected_ids):
            raise ValueError('duplicate candidate IDs')
        if any(r['identification_qvalue'] for r in psms):
            raise ValueError('unexpected numeric q-values in published candidate cohort')
        native = package / 'native'
        with np.load(native / 'candidate_ions' / run / 'candidate_ions.npz', allow_pickle=True) as ions:
            if ions['candidate_id'].tolist() != expected_ids:
                raise ValueError('candidate tensor order differs from manifest')
            offsets = ions['deepflr_offsets']
            deep, prosit = ions['deepflr_values'], ions['prosit_values']
            expected_lengths = [len(c['peptide_sequence']) - 1 for c in candidates]
            if (len(offsets) != len(candidates) + 1 or offsets[0] != 0
                    or not np.array_equal(np.diff(offsets), expected_lengths)
                    or deep.shape != (int(offsets[-1]), 36)
                    or prosit.shape != (len(candidates), 174)
                    or not np.isfinite(deep).all() or not np.isfinite(prosit).all()):
                raise ValueError('invalid experimental ion tensors')
        phossight = list(read_tsv(native / 'phossight' / run / 'candidate_inputs.tsv'))
        if [r['candidate_id'] for r in phossight] != expected_ids:
            raise ValueError('PhosSight candidate coverage differs')
        for method in ('ascorepro', 'ptmprophet', 'phosphors'):
            coverage = list(read_tsv(native / method / run / 'input_coverage.tsv'))
            if len(coverage) != len(psms) or any(r['status'] != 'ready' for r in coverage):
                raise ValueError(f'{method} has incomplete input coverage: {run}')
        ET.parse(native / 'phosphors' / run / 'input.xml')
        pepxml = native / 'ptmprophet' / run / f'{run}.benchmark.pepXML'
        tree = ET.parse(pepxml)
        if len(tree.findall('.//{*}spectrum_query')) != len(psms):
            raise ValueError('pepXML spectrum count differs')
        for status in (r for r in statuses if r['run_id'] == run):
            wanted = 'component_inputs_prepared' if status['method'] == 'PhosSight' else 'ready'
            if status['status'] != wanted or not Path(status['input_path']).exists():
                raise ValueError(f'unexpected tool input status: {status}')
        details.append({'run_id': run, 'psms': len(psms), 'candidates': len(candidates),
                        'tensor_coordinates_validated': True, 'native_input_coverage': 'complete'})
    result = {'dataset': 'PXD023665', 'status': 'input_validation_passed',
              'psms': sum(r['psms'] for r in details),
              'candidates': sum(r['candidates'] for r in details), 'runs': details,
              'tool_status_counts': dict(Counter(f"{r['method']}:{r['status']}" for r in statuses)),
              'all_six_full_workflows_ready': False, 'predictions_run': False,
              'phossight_remaining': 'audited unfiltered search/PIN and model-derived rescoring features',
              'independent_localization_truth': False, 'numeric_qvalues_available': False,
              'spectrum_qc': json.loads((OUTPUT / 'qc/spectrum_asset_summary.json').read_text())}
    save_json(package / 'audit/input_verification.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
