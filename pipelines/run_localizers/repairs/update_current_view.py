"""Select corrected results, compute actual common cohorts and separate runtime protocols."""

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
import json
import os
from pathlib import Path
import sys
import time

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipelines.run_localizers.verification_common import ROOT, DATASETS, METHODS, read_tsv, save, js, digest
from pipelines.run_localizers.evaluate_campaign import calculate, sites

BASE = ROOT / 'results/nine_method_benchmark/unified_rerun_v1'
OUT = BASE / 'current_view_v3'


def choose(dataset, method, input_hash):
    paths = [BASE / 'runs' / dataset / method / 'repeat_1/native' / method]
    if method == 'LuciPHOr2':
        paths += [BASE / 'adapter_corrections_v2' / dataset / method,
                  BASE / 'result_repairs_v3' / dataset / method / 'run_1/native' / method,
                  BASE / 'result_repairs_v3' / dataset / method / 'confidence_recovery/native' / method,
                  BASE / 'result_repairs_v3' / dataset / method / 'merged_confidence_cohorts']
    selected = None
    for path in paths:
        if not (path / 'evaluation/completed.json').exists():
            continue
        receipt = json.loads((path / 'completed.json').read_text())
        if receipt.get('input_sha256') not in (None, input_hash):
            raise ValueError('Corrected result has different frozen input: ' + str(path))
        rows = pd.read_parquet(path / 'evaluation/psm_results.parquet').to_dict('records')
        rank = (sum(bool(r['method_evaluable']) for r in rows),
                sum(bool(r['candidate_set_verified']) for r in rows))
        if selected is None or rank >= selected[2]:
            selected = path, rows, rank
    return selected


def runtime(path, dataset, method):
    for p in [path.parent.parent / 'measurement.json', path / 'repair_execution.json']:
        if p.exists():
            record = json.loads(p.read_text())
            return dict(dataset=dataset, method=method, source=str(path), receipt=str(p),
                wall_seconds=record.get('wall_seconds', record.get('ordinary_wall_seconds')),
                protocol=record.get('formal_timing_protocol', 'ORDINARY_CORRECTION_EXECUTION'),
                controlled_comparable_timing=record.get('controlled_comparable_timing',
                    record.get('formal_timing_protocol') == 'unified_rerun_v1'),
                requested_threads=record.get('requested_threads', 4 if record.get('formal_timing_protocol') == 'unified_rerun_v1' else None),
                concurrent_execution=record.get('concurrent_execution', False),
                peak_rss_bytes_sampled=record.get('peak_rss_bytes_sampled'),
                cpu_seconds_sampled_lower_bound=record.get('cpu_seconds_sampled_lower_bound'))
    return dict(dataset=dataset, method=method, source=str(path), wall_seconds=None,
                protocol='NOT_MEASURED_FOR_SELECTED_CONFIGURATION', controlled_comparable_timing=False)


def update():
    statuses, metrics, selections, runtimes, common_counts, blockers, available = [], [], [], [], [], [], []
    site_metrics, flr_metrics, changed = [], [], []
    for ds in DATASETS:
        inp = BASE / 'frozen_inputs' / ds
        input_hash = digest(inp / 'benchmark_psm.tsv')
        inputs = read_tsv(inp / 'benchmark_psm.tsv')
        truths = {r['psm_id']: r for r in read_tsv(inp / 'verified_truth.tsv')}
        universe = {(ds, r['peptide_sequence'], s) for r in inputs
                    for s in sites(truths[r['psm_id']]['true_phospho_sites'])}
        cells = {m: choose(ds, m, input_hash) for m in METHODS}
        ready = all(cells.values())
        common = set(r['psm_id'] for r in inputs)
        for cell in cells.values():
            if cell:
                common &= {r['psm_id'] for r in cell[1] if r['method_evaluable']}
        if not ready:
            common = None
        common_counts.append(dict(dataset=ds, status='COMPUTED_ALL_NINE' if ready else 'WAITING_FOR_ALL_NINE',
            common_evaluable_psms=len(common) if common is not None else None,
            available_methods=sum(v is not None for v in cells.values()),
            comparison_scope='INCLUDES_EXPLORATORY_DEEPFLR_AND_PDEEP2_VARIANT' if ds in {'PXD006722','PXD004573'} else 'DECLARED_METHOD_CONFIGURATIONS'))
        cohorts = []
        for psm in inputs:
            cohorts.append(dict(psm_id=psm['psm_id'], spectrum_id=psm['spectrum_id'],
                 full_input=True, truth_verified=True,
                 common_evaluable=psm['psm_id'] in common if common is not None else None))
        # Per-method membership is joined by ID, avoiding quadratic PSM lookups.
        cohort_frame = pd.DataFrame(cohorts)
        for method, cell in cells.items():
            if cell:
                mapping = {r['psm_id']: bool(r['method_evaluable']) for r in cell[1]}
                cohort_frame[method] = cohort_frame.psm_id.map(mapping)
            else:
                cohort_frame[method] = None
        target = OUT / 'cohorts' / (ds + '.parquet')
        target.parent.mkdir(parents=True, exist_ok=True)
        cohort_frame.to_parquet(target, index=False)
        for method, cell in cells.items():
            if not cell:
                statuses.append(dict(dataset=ds, method=method, result_status='PENDING_EXECUTION_OR_EVALUATION'))
                continue
            path, rows, rank = cell
            assert {r['psm_id'] for r in rows} == set(truths), (ds, method, 'PSM identity mismatch')
            for row in rows:
                assert sites(row['truth_sites']) == sites(truths[row['psm_id']]['true_phospho_sites'])
                row['common_evaluable'] = row['psm_id'] in common if common is not None else False
            stat, site, flr = calculate(ds, method, rows, universe, len(inputs), len(truths))
            stat.update(common_cohort_status='COMPUTED_ALL_NINE' if ready else 'PENDING_ALL_NINE')
            if not ready:
                stat['common_evaluable_psms'] = None
                stat['common_cohort_accuracy'] = None
            heavy = ds in {'PXD006722','PXD004573'}
            variant = 'EXPLORATORY_ISOTOPE_MASS_INTENSITY_TRANSFER' if heavy and method == 'DeepFLR' else 'AUTHOR_PDEEP2_ALLMOD_ALTERNATIVE' if heavy and method == 'DeepMS2-phospho' else 'FROZEN_PRETRAINED_RELOCALIZATION' if method == 'DeepRescore2' else 'CURRENT_NATIVE_CONFIG'
            if method=='LuciPHOr2' and path.name=='merged_confidence_cohorts':variant='LUCIPHOR2_SEPARATE_NATIVE_CONFIDENCE_COHORTS'
            use = 'EXPLORATORY_ONLY' if variant.startswith('EXPLORATORY') else 'EVALUABLE_EXPLICIT_VARIANT' if variant.startswith('AUTHOR') else 'EVALUABLE_WITH_REPORTED_COVERAGE'
            stat.update(method_variant=variant, result_use=use, candidate_coverage_reason='Canonical candidate counts from selected current output; full reference chemistry is a separate validation dimension')
            # Candidate coverage is missing when native scores have not been exported.
            if method == 'LuciPHOr2' and not any(r['candidate_count_observed'] for r in rows):
                stat['candidate_coverage'] = None
                stat['candidate_coverage_reason'] = 'NATIVE_FULL_CANDIDATE_EXPORT_PENDING'
            destination = OUT / 'cells' / ds / method
            save(destination / 'psm_results.parquet', rows)
            save(destination / 'metrics.csv', [stat])
            js(destination / 'source.json', dict(source=str(path), input_sha256=input_hash,
                selected_psm_results_sha256=digest(path / 'evaluation/psm_results.parquet'),
                truth_rules='T1/T2/T3 unchanged', source_scores_modified=False))
            metrics.append(stat);site_metrics.append(site);flr_metrics.extend(flr)
            selections.append(dict(dataset=ds, method=method, source=str(path), input_sha256=input_hash, result_use=use, method_variant=variant))
            if path != BASE / 'runs' / ds / method / 'repeat_1/native' / method:
                changed.append(dict(dataset=ds, method=method, corrected_source=str(path), evaluated_psms=stat['evaluable_psms']))
            timed = runtime(path, ds, method);runtimes.append(timed)
            statuses.append(dict(dataset=ds, method=method, result_status='SELECTED_EVALUATED', result_use=use,
                source=str(path), evaluable_psms=stat['evaluable_psms'], candidate_coverage=stat['candidate_coverage'],
                common_cohort_status=stat['common_cohort_status'], runtime_protocol=timed['protocol'], final_verified=False))
            available.append(dict(dataset=ds, method=method, source=str(path), predictions=(path / 'localization_summary.tsv').exists(),
                candidate_scores=(path / 'candidate_scores.tsv').exists(), native_reference_arrays=any(path.glob('*arrays.npz')),
                native_matched_peak_files=len(list(path.glob('*matchedPks*'))),
                unavailable_native_fields='NOT_AVAILABLE where not exported; no fabricated values'))
            if use == 'EXPLORATORY_ONLY':
                blockers.append(dict(dataset=ds, method=method, issue='NO_VALIDATED_NATIVE_HEAVY_INTENSITY_ENCODING',
                    action='Retain exploratory outputs; independent compatible light/heavy validation or native compatible model required; no weight changes authorized'))
            if stat['evaluable_psms'] < len(inputs):
                blockers.append(dict(dataset=ds, method=method, issue='PARTIAL_EVALUABLE_INPUT',
                    affected_psms=len(inputs)-stat['evaluable_psms'], action='See complete per-PSM exclusions; retain supported/evaluable results'))
    save(OUT / 'benchmark_execution_status.csv', statuses)
    save(OUT / 'benchmark_metrics.csv', metrics)
    save(OUT / 'selected_results.csv', selections)
    save(OUT / 'corrected_results_merged.csv', changed)
    save(OUT / 'common_cohort_counts.csv', common_counts)
    save(OUT / 'benchmark_resource_usage.csv', runtimes)
    save(OUT / 'benchmark_site_recovery.csv', site_metrics)
    save(OUT / 'benchmark_flr_retention.csv', flr_metrics)
    save(OUT / 'output_availability.csv', available)
    save(OUT / 'figure_analysis_readiness.csv', [dict(r, formal_figures_executed=False) for r in available])
    save(OUT / 'remaining_blockers.tsv', blockers)
    frame = pd.DataFrame(metrics)
    for field, name in [('top1_accuracy','accuracy'), ('localization_coverage','coverage'), ('common_cohort_accuracy','common_accuracy')]:
        frame.pivot(index='dataset', columns='method', values=field).to_csv(OUT / f'benchmark_{name}_matrix.csv', na_rep='NA')
    rf = pd.DataFrame(runtimes)
    rf.pivot(index='dataset', columns='method', values='wall_seconds').to_csv(OUT / 'benchmark_runtime_matrix.csv', na_rep='NA')
    for protocol, group in rf.groupby('protocol'):
        group.pivot(index='dataset', columns='method', values='wall_seconds').to_csv(OUT / ('benchmark_runtime_'+protocol+'.csv'), na_rep='NA')
    js(OUT / 'runtime_interpretation.json', dict(matrix='Actual elapsed time under each recorded protocol; no equal-resource ranking',
        per_protocol_matrices=True, identical_resources_across_all_cells=False,
        further_controlled_timing='Deferred until execution/coverage repairs stabilize; no automatic repeated timing runs'))
    js(OUT / 'benchmark_final_manifest.json', dict(updated_utc=pd.Timestamp.now(tz='UTC').isoformat(),
        selected_cells=len(metrics), expected_cells=90, corrected_cells_selected=len(changed),
        datasets_with_all_nine_common_cohort=sum(r['status']=='COMPUTED_ALL_NINE' for r in common_counts),
        sources=selections, final_verified=False, runtime_protocols_mixed=True,
        historical_results_overwritten=False, figures_or_training_executed=False))
    report = '# Current benchmark results after targeted repairs\n\n'
    report += f'{len(metrics)}/90 evaluated cells selected; {len(changed)} corrected cells selected.\n\n'
    report += 'Current input, truth and candidate rules remain frozen. Corrected LuciPHOr2 outputs replace older selections only when evaluable coverage does not decrease. All-nine common cohorts are actual intersections; unfinished datasets have NA, not zero. Heavy DeepFLR remains exploratory; pDeep2 heavy results are an explicit prediction variant.\n\n'
    report += 'Runtime values belong to selected output configurations. Four-core serial, eight-core concurrent, ordinary corrections and transitional execution must be distinguished. No equal-resource speed ranking or automatic FINAL_VERIFIED claim is made.\n'
    (OUT / 'FINAL_BENCHMARK_REPORT.md').write_text(report)
    print(f'Selected {len(metrics)}/90 cells; corrected {len(changed)}; complete common cohorts {sum(r["status"]=="COMPUTED_ALL_NINE" for r in common_counts)}', flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch', action='store_true');args=parser.parse_args()
    while True:
        update()
        if not args.watch:
            break
        time.sleep(120)
