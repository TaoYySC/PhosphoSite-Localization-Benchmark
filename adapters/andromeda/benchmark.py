#!/usr/bin/env python3
"""Run legacy Andromeda on the frozen cohorts used by the existing methods.

Inference reads identification/candidate metadata only. Evaluation is a separate
call to adapters/deepms2/evaluate_method.py.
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
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from adapters.andromeda.build import ROOT, build, sha256
from adapters.phosphors.prepare_input import parse_mgf

VERSION = 'legacy_andromeda_v8_source_headless_adapter_v1'
PARAMETER_ID = 'legacy_hcd_20ppm_top10_explicit_oxidation_v1'
PROJECTION = ['psm_id', 'search_psm_id', 'spectrum_id', 'raw_file', 'run_id', 'native_scan',
              'peptide_sequence', 'charge', 'candidate_sites', 'candidate_count', 'oxidation_sites']
STANDARD_FIELDS = ['psm_id', 'dataset', 'method', 'predicted_sites', 'raw_score',
    'localization_probability', 'estimated_flr', 'supported', 'successfully_predicted',
    'failure_reason', 'method_variant', 'spectrum_id', 'best_score', 'delta_score',
    'top_tie_count', 'top_isoform_sets', 'prediction_status', 'candidate_count',
    'matched_peaks', 'incomplete', 'probability_sum', 'native_best_sites']
CANDIDATE_FIELDS = ['psm_id', 'spectrum_id', 'candidate_id', 'candidate_sites', 'raw_score',
    'candidate_probability', 'rank', 'is_top_tied', 'tool', 'tool_version', 'parameter_set_id']
SITE_FIELDS = ['psm_id', 'spectrum_id', 'position', 'residue', 'probability']
COVERAGE_FIELDS = ['psm_id', 'spectrum_id', 'expected_candidate_count', 'scored_candidate_count',
    'exported_candidate_count', 'top_tie_count', 'status', 'reason_code']


def read_tsv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write_tsv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def load_inputs(dataset, frozen, package, limit=0):
    # Deliberate allowlist: PXD000138's old source also contains truth columns.
    # They are not retained, consulted or exported by this inference adapter.
    with frozen.open(newline='') as f:
        selected = [{key: row[key] for key in PROJECTION} for row in csv.DictReader(f, delimiter='\t')]
    if limit:
        selected = selected[:limit]
    ids = [r['psm_id'] for r in selected]
    spectra = {r['spectrum_id'] for r in selected}
    if len(ids) != len(set(ids)) or len(spectra) != len(ids):
        raise ValueError('Duplicate PSM or spectrum identity')
    common = {r['spectrum_id']: r for r in read_tsv(package / 'common/psm_manifest.tsv') if r['spectrum_id'] in spectra}
    for r in selected:
        c = common[r['spectrum_id']]
        for field in ['raw_file', 'native_scan', 'peptide_sequence', 'charge', 'candidate_sites']:
            if r[field] != c[field]:
                raise ValueError(f'Frozen/common identity mismatch: {r["psm_id"]} {field}')
        if r['search_psm_id'] != c['benchmark_psm_id'] or int(r['candidate_count']) != int(c['candidate_combination_count']):
            raise ValueError('Search identity/candidate count mismatch')
        if c['fragmentation'].upper() != 'HCD' or int(c['n_phospho']) != 1:
            raise ValueError('This frozen adapter supports HCD single phosphorylation')
        actual_sites = [i for i, aa in enumerate(r['peptide_sequence'], 1) if aa in 'STY']
        if r['candidate_sites'] != ';'.join(map(str, actual_sites)) or int(r['candidate_count']) != len(actual_sites):
            raise ValueError('Candidate space differs from all STY sites')
        mods = json.loads(c['other_modifications'])
        if any(m['name'] != 'Oxidation' for m in mods):
            raise ValueError(f'Unsupported other modification: {mods}')
        oxidation = sorted(int(m['position']) for m in mods)
        old_oxidation = sorted(int(p) for p in r['oxidation_sites'].split(';') if p)
        if oxidation != old_oxidation or any(p < 1 or p > len(r['peptide_sequence']) or r['peptide_sequence'][p-1] != 'M' for p in oxidation):
            raise ValueError('Fixed oxidation identity mismatch')
        r['n_phospho'] = 1
        r['other_modifications'] = json.dumps(mods, separators=(',', ':'))
        r['dataset'] = dataset
        if dataset == 'PXD023665':
            stem = Path(r['raw_file']).stem
            r['source_mgf'] = str(ROOT / f'results/PXD023665/preprocessing/spectra/{stem}/{stem}.mgf')
    candidates = {}
    for c in read_tsv(package / 'common/candidate_manifest.tsv'):
        if c['spectrum_id'] in spectra:
            key = (c['spectrum_id'], c['candidate_sites'])
            if key in candidates:
                raise ValueError('Duplicate candidate ID mapping')
            candidates[key] = c['candidate_id']
    if len(candidates) != sum(int(r['candidate_count']) for r in selected):
        raise ValueError('Candidate mapping coverage mismatch')
    return selected, candidates


def run_shard(raw_file, rows, output, dotnet, assembly, config_path, resume):
    start = time.monotonic()
    shard = output / 'shards' / Path(raw_file).stem
    for part in ['input', 'raw', 'logs']:
        (shard / part).mkdir(parents=True, exist_ok=True)
    state_path = shard / 'run_status.json'
    source_mgf = Path(rows[0]['source_mgf']) if rows[0].get('source_mgf') else ROOT / f'results/{rows[0]["dataset"]}/formal/spectra/{Path(raw_file).stem}/{Path(raw_file).stem}.mgf'
    if any(r.get('source_mgf', str(source_mgf)) != str(source_mgf) for r in rows):
        raise ValueError('Mixed spectrum sources in one shard')
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode() + config_path.read_bytes() + sha256(assembly).encode() + sha256(source_mgf).encode()).hexdigest()
    raw_path = shard / 'raw/localizations.jsonl'
    if resume and state_path.exists():
        state = json.loads(state_path.read_text())
        if state['fingerprint'] != fingerprint:
            raise ValueError(f'Resume inputs/config/source differ: {raw_file}')
        if state['execution_status'] == 'complete' and raw_path.is_file() and state.get('raw_sha256') == sha256(raw_path):
            return state
    expected = {int(r['native_scan']) for r in rows}
    spectra = parse_mgf(source_mgf, expected)
    input_path = shard / 'input/spectra.jsonl'
    preflight = {}
    with input_path.open('w') as f:
        for r in rows:
            psm = r['psm_id']
            try:
                peaks = sorted((float(mz), float(intensity)) for mz, intensity in spectra[int(r['native_scan'])])
                if not peaks or any(not math.isfinite(mz) or not math.isfinite(v) or mz <= 0 or v < 0 for mz, v in peaks):
                    raise ValueError('Invalid/empty spectrum')
                item = dict(Id=psm, Sequence=r['peptide_sequence'], Charge=int(r['charge']), PhosphoCount=1,
                    OxidationSites=[int(m['position']) for m in json.loads(r['other_modifications']) if m['name']=='Oxidation'],
                    FixedInputModifications=[dict(Position=int(m['position']),Name=m['name']) for m in json.loads(r['other_modifications']) if m['name']!='Oxidation'],
                    Mz=[mz for mz, _ in peaks], Intensity=[v for _, v in peaks])
                f.write(json.dumps(item, separators=(',', ':')) + '\n')
            except (ValueError, KeyError) as exc:
                preflight[psm] = str(exc)
    del spectra
    write_tsv(shard / 'input/manifest.tsv', rows, list(rows[0]))
    command = [dotnet, str(assembly), str(input_path), str(raw_path), str(config_path)]
    with (shard / 'logs/run.log').open('w') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    if preflight:
        with raw_path.open('a') as f:
            for psm, message in preflight.items():
                f.write(json.dumps(dict(Id=psm, Status='error', Error='PREFLIGHT: ' + message)) + '\n')
    state = dict(raw_file=raw_file, execution_status='complete', fingerprint=fingerprint,
        expected_psms=len(rows), preflight_errors=len(preflight), source_mgf=str(source_mgf),
        source_mgf_sha256=sha256(source_mgf), raw_sha256=sha256(raw_path),
        elapsed_seconds=time.monotonic()-start, command=command)
    state_path.write_text(json.dumps(state, indent=2))
    return state


def collect(rows, candidate_ids, output, params):
    metadata = {r['psm_id']: r for r in rows}
    seen = set()
    stats = Counter()
    bench = output / 'benchmark'
    bench.mkdir(exist_ok=True)
    paths = [output / 'standardized_predictions.tsv', bench / 'localization_summary.tsv',
             bench / 'candidate_scores.tsv', bench / 'site_probabilities.tsv', bench / 'coverage.tsv']
    handles = [p.open('w', newline='') for p in paths]
    try:
        writers = [csv.DictWriter(f, fieldnames=fields, delimiter='\t') for f, fields in zip(handles,
            [STANDARD_FIELDS, STANDARD_FIELDS, CANDIDATE_FIELDS, SITE_FIELDS, COVERAGE_FIELDS])]
        for w in writers: w.writeheader()
        for path in sorted((output / 'shards').glob('*/raw/localizations.jsonl')):
            for line in path.open():
                r = json.loads(line)
                psm = r['Id']
                if psm in seen or psm not in metadata:
                    raise ValueError(f'Unexpected/duplicate result: {psm}')
                seen.add(psm)
                m = metadata[psm]
                n = int(m['candidate_count'])
                record = dict.fromkeys(STANDARD_FIELDS, '')
                record.update(psm_id=psm, dataset=m['dataset'], method='Andromeda',
                    supported=True, successfully_predicted=False, method_variant=VERSION,
                    spectrum_id=m['spectrum_id'], candidate_count=n)
                candidates = r.get('Candidates', [])
                reason = r.get('Error', '')
                status = 'tool_error'
                if r['Status'] == 'ok':
                    expected_sites = {int(s) for s in m['candidate_sites'].split(';')}
                    observed_sites = [tuple(c['Sites']) for c in candidates]
                    valid = (not r['Incomplete'] and r['CandidateCount'] == n == len(candidates)
                        and len(set(observed_sites)) == n and {x[0] for x in observed_sites if len(x) == 1} == expected_sites
                        and len(r['SiteProbabilities']) == len(m['peptide_sequence'])
                        and abs(sum(r['SiteProbabilities'])-1) < 1e-5
                        and all(math.isfinite(x) and 0 <= x <= 1 for x in r['SiteProbabilities'])
                        and all(math.isfinite(c['Score']) for c in candidates))
                    if not valid:
                        reason = 'CANDIDATE_OR_PROBABILITY_VALIDATION_FAILED'
                    else:
                        candidates.sort(key=lambda c: (-c['Score'], c['Sites']))
                        top = candidates[0]
                        tied = [c for c in candidates if abs(c['Score']-top['Score']) <= 1e-10]
                        posterior = [10 ** ((c['Score']-top['Score'])/10) for c in candidates]
                        total = sum(posterior)
                        status = 'valid_unique' if len(tied) == 1 else 'valid_tie'
                        site = top['Sites'][0]
                        record.update(predicted_sites=str(site), raw_score=r['Delta'],
                            localization_probability=r['SiteProbabilities'][site-1], successfully_predicted=True,
                            best_score=r['Score'], delta_score=r['Delta'], top_tie_count=len(tied),
                            top_isoform_sets='|'.join(';'.join(map(str, c['Sites'])) for c in tied),
                            prediction_status=status, matched_peaks=r['MatchedPeaks'], incomplete=r['Incomplete'],
                            probability_sum=sum(r['SiteProbabilities']), native_best_sites=';'.join(map(str, r['BestSites'])))
                        if abs(top['Score'] - r['Score']) > 1e-8:
                            raise ValueError('Native/candidate maximum mismatch')
                        for rank, (c, prob) in enumerate(zip(candidates, posterior), 1):
                            site_key = ';'.join(map(str, c['Sites']))
                            writers[2].writerow(dict(psm_id=psm, spectrum_id=m['spectrum_id'],
                                candidate_id=candidate_ids[m['spectrum_id'], site_key], candidate_sites=site_key,
                                raw_score=c['Score'], candidate_probability=prob/total, rank=rank,
                                is_top_tied=abs(c['Score']-top['Score']) <= 1e-10, tool='Andromeda',
                                tool_version=VERSION, parameter_set_id=params))
                        for pos in sorted(expected_sites):
                            if abs(r['SiteProbabilities'][pos-1] - next(prob/total for c, prob in zip(candidates, posterior) if c['Sites'] == [pos])) > 1e-5:
                                raise ValueError('Native probability/candidate posterior mismatch')
                            writers[3].writerow(dict(psm_id=psm, spectrum_id=m['spectrum_id'], position=pos,
                                residue=m['peptide_sequence'][pos-1], probability=r['SiteProbabilities'][pos-1]))
                if status == 'tool_error':
                    record.update(failure_reason=reason, prediction_status='tool_error')
                writers[0].writerow(record); writers[1].writerow(record)
                writers[4].writerow(dict(psm_id=psm, spectrum_id=m['spectrum_id'], expected_candidate_count=n,
                    scored_candidate_count=len(candidates), exported_candidate_count=len(candidates) if status != 'tool_error' else 0,
                    top_tie_count=record['top_tie_count'], status=status, reason_code=reason))
                stats[status] += 1
                stats['candidate_rows'] += len(candidates) if status != 'tool_error' else 0
    finally:
        for f in handles: f.close()
    if seen != set(metadata):
        raise ValueError(f'Missing outputs: {len(set(metadata)-seen)}')
    summary = dict(dataset=rows[0]['dataset'], method='Andromeda', expected_psm_count=len(rows),
        coverage_rows=len(seen), coverage_complete=True, status_counts=dict(stats),
        truth_passed_to_inference=False, scoring_formula_changed=False,
        tie_break_rule='highest raw candidate score then lowest peptide-relative position; ties also explicitly reported',
        raw_score_semantics='native best-minus-runner-up delta; not a calibrated probability or estimated FLR',
        single_phosphorylation_only=True, other_modification_handling='oxidation fixed at identification positions')
    (bench / 'run_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--dataset',
        choices=[
            'PXD000138', 'PXD031171', 'PXD028601', 'PXD006722', 'PXD007058', 'PXD008707',
            'PXD004573', 'PXD013210', 'PXD014525', 'PXD000759', 'PXD023665',
        ],
        required=True,
    )
    p.add_argument('--benchmark-psm', type=Path)
    p.add_argument('--package', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--assembly', type=Path)
    p.add_argument('--dotnet', default=shutil.which('dotnet') or os.environ.get("DOTNET_BIN", "dotnet"))
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--fragment-tolerance', type=float, default=20)
    p.add_argument('--tolerance-unit', choices=['ppm', 'Da'], default='ppm')
    p.add_argument('--limit', type=int, default=0, help='Preparation smoke test only; zero runs the complete frozen cohort')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.dataset == 'PXD000138':
        default_frozen = 'results/PXD000138/dl_benchmark_v1/benchmark_psm.tsv'
        default_package = 'results/PXD000138/benchmark_inputs/msfragger_primary'
    elif args.dataset == 'PXD023665':
        # truth-free real cohort; same frozen PSM table and candidate package as the other nine tools
        default_frozen = 'results/PXD023665/nine_tools/inference/benchmark_psm.tsv'
        default_package = 'results/PXD023665/benchmark_inputs/published_maxquant_candidates'
    elif args.dataset == 'PXD031171':
        default_frozen = 'results/PXD031171/strict_frozen_zero_shot_fullcohort_v1/inference/benchmark_psm.tsv'
        default_package = 'results/PXD031171/benchmark_inputs/published_comet_lda'
    else:
        # synthetic DDA pilots
        default_frozen = f'results/{args.dataset}/dl_benchmark_v1/benchmark_psm.tsv'
        default_package = f'results/{args.dataset}/benchmark_inputs/msfragger_primary'
    frozen = (args.benchmark_psm or ROOT / default_frozen).resolve()
    package = (args.package or ROOT / default_package).resolve()
    output = args.output_dir.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError('Output exists; use a new directory or --resume with identical inputs')
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    assembly = args.assembly.resolve() if args.assembly else build(output / 'build', args.dotnet)
    rows, candidates = load_inputs(args.dataset, frozen, package, args.limit)
    settings = dict(Tolerance=args.fragment_tolerance, ToleranceUnit=args.tolerance_unit, Topx=10,
        HigherCharges=True, IncludeWater=True, IncludeAmmonia=True)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError('Existing config differs')
    config_path.write_text(json.dumps(settings, indent=2))
    write_tsv(output / 'input_manifest.tsv', rows, list(rows[0]))
    run_manifest = dict(dataset=args.dataset, cohort_psms=len(rows), limit=args.limit,
        frozen_psm_source=str(frozen), frozen_source_sha256=sha256(frozen),
        common_psm_sha256=sha256(package / 'common/psm_manifest.tsv'),
        candidate_manifest_sha256=sha256(package / 'common/candidate_manifest.tsv'),
        assembly=str(assembly), assembly_sha256=sha256(assembly),
        adapter_sha256=sha256(Path(__file__)), inference_field_allowlist=PROJECTION,
        truth_exported=False, initial_localization_exported=False, settings=settings,
        preprocessing='same per-run MGF files as prior adapters; all supplied peaks sorted by m/z; native CalcSpecTopx; no external deisotoping',
        parameter_note='20 ppm native HCD/smoke preset; previous tools retain their own presets (some use 0.02 Da)',
        dotnet_version=subprocess.check_output([args.dotnet, '--version'], text=True).strip())
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != run_manifest:
        raise ValueError('Resume run manifest differs')
    manifest_path.write_text(json.dumps(run_manifest, indent=2))
    groups = defaultdict(list)
    for r in rows: groups[r['raw_file']].append(r)
    print(f'{args.dataset}: {len(rows)} PSMs, {len(groups)} runs, {len(candidates)} candidates, {args.workers} workers', flush=True)
    states = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_shard, raw, group, output, args.dotnet, assembly, config_path, args.resume): raw for raw, group in groups.items()}
        for f in as_completed(futures):
            state = f.result()
            states.append(state)
            print(f'{args.dataset}: {len(states)}/{len(groups)} shards complete; {state["raw_file"]}: {state["expected_psms"]} PSMs', flush=True)
    summary = collect(rows, candidates, output, PARAMETER_ID if settings['Tolerance'] == 20 and settings['ToleranceUnit'] == 'ppm' else 'legacy_hcd_custom')
    source_manifest = json.loads((assembly.parent.parent / 'source_manifest.json').read_text())
    original = Path(source_manifest['source_root'])
    if not all(sha256(original / name) == value for name, value in source_manifest['original_sha256'].items()):
        raise ValueError('Original source has changed during execution')
    summary.update(elapsed_seconds=time.monotonic()-start, original_source_unchanged=True,
        shard_count=len(states), fixed_oxidation_psms=sum(bool(r['oxidation_sites']) for r in rows))
    (output / 'validation_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if summary['status_counts'].get('tool_error', 0):
        raise SystemExit('Some PSMs failed; failures retained in fixed denominator')


if __name__ == '__main__':
    main()
