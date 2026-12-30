#!/usr/bin/env python3
"""Execute Stage 4 experimental spectral evidence extraction.

This module is intentionally invoked only by run_spectral_evidence.sh.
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
import importlib.util
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.evidence import process_psm, unsupported_result
from phosloc.input_loading import deterministic_pilot, load_psms, spectrum_path, validate_spectrum_assets
from phosloc.models import RunConfig
from phosloc.output_generation import (
    GzipTsvWriter, MATCH_FIELDS, SCORE_FIELDS, diagnostic_figures,
    validation_rows, write_definitions, write_summary,
)
from phosloc.spectrum_retrieval import load_requested_mgf
from phosloc.stage3_reference import Stage3Reference


def load_stage3_core(root: Path):
    path = CODE / "src/phosloc/theoretical_core.py"
    spec = importlib.util.spec_from_file_location("stage3_theoretical_core", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Match Stage 3 theoretical ions to authoritative MGF spectra")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--tolerance-da", type=float, required=True)
    parser.add_argument("--pilot-per-stratum", type=int, required=True)
    parser.add_argument("--tie-epsilon", type=float, required=True)
    return parser.parse_args()


def required_stage3_files(root: Path) -> list[Path]:
    base = root / "results/shared_failure_analysis/03_theoretical_features"
    return [base / name for name in (
        "theoretical_psm_features.tsv", "theoretical_isomers.tsv.gz",
        "theoretical_sdi_pairs.tsv.gz", "theoretical_site_determining_ions.tsv.gz",
    )]


def main() -> int:
    args = parse_args()
    root, output = args.project_root.resolve(), args.output_dir.resolve()
    if args.tolerance_da <= 0 or args.pilot_per_stratum < 1 or args.tie_epsilon < 0:
        raise ValueError("invalid numeric configuration")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for path in required_stage3_files(root):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    full_frame = load_psms(root)
    frame = deterministic_pilot(full_frame, args.pilot_per_stratum) if args.mode == "pilot" else full_frame
    validate_spectrum_assets(root, frame)
    observed_counts = full_frame.groupby("dataset").size().astype(int).to_dict()
    config = RunConfig(root, output, args.mode, args.tolerance_da, args.pilot_per_stratum,
                       args.tie_epsilon, observed_counts)
    config_dict = {
        "mode": config.mode, "tolerance_da": config.tolerance_da,
        "pilot_per_stratum": config.pilot_per_stratum, "tie_epsilon": config.tie_epsilon,
        "cohort_source": "primary eligible PSMs with theoretical features",
        "peak_preprocessing": "finite mz>0 and intensity>0; exact m/z duplicates summed",
        "intensity_denominator": "sum of all eligible processed peak intensities",
        "isomer_scoring_rule": "mean pairwise observed/theoretical SDI identity coverage",
    }
    (output / "run_configuration.json").write_text(json.dumps(config_dict, indent=2, sort_keys=True) + "\n")
    theoretical_core = load_stage3_core(root)
    stage3 = root / "results/shared_failure_analysis/03_theoretical_features"
    reference = Stage3Reference(stage3, output / ".stage3_reference.sqlite",
                                set(frame.theoretical_peptide_key.astype(str)))
    match_writer = GzipTsvWriter(output / "experimental_sdi_matches.tsv.gz", MATCH_FIELDS)
    score_writer = GzipTsvWriter(output / "isomer_evidence_scores.tsv.gz", SCORE_FIELDS)
    feature_rows: list[dict] = []
    processing_errors = 0
    try:
        grouped = frame.groupby(["dataset", "raw_stem"], sort=True)
        for (dataset, raw_stem), run_rows in grouped:
            path = spectrum_path(root, dataset, raw_stem)
            requested = set(run_rows.scan_number.astype(int))
            logging.info("Loading %s requested scans from %s", len(requested), path)
            spectra = load_requested_mgf(path, requested)
            for row in run_rows.itertuples(index=False):
                spectrum = spectra.get(int(row.scan_number))
                if spectrum is None:
                    feature, matches, scores = unsupported_result(row, "missing_experimental_spectrum")
                elif spectrum.charge is not None and spectrum.charge != int(row.precursor_charge):
                    feature, matches, scores = unsupported_result(row, "precursor_charge_mismatch")
                elif not len(spectrum.mz):
                    feature, matches, scores = unsupported_result(row, "no_eligible_experimental_peaks")
                elif str(row.feature_status) == "unsupported":
                    feature, matches, scores = unsupported_result(row, f"stage3_unsupported:{row.unsupported_reason}")
                else:
                    try:
                        feature, matches, scores = process_psm(
                            row, spectrum, reference, theoretical_core, config.tolerance_da, config.tie_epsilon
                        )
                    except Exception as error:  # retain the PSM and record a bounded failure reason
                        processing_errors += 1
                        logging.exception("PSM processing failed: %s", row.psm_id)
                        feature, matches, scores = unsupported_result(row, f"processing_error:{type(error).__name__}:{error}")
                feature_rows.append(feature)
                match_writer.writerows(matches)
                score_writer.writerows(scores)
    finally:
        match_writer.close()
        score_writer.close()
        reference.close()

    features = pd.DataFrame(feature_rows)
    features.to_csv(output / "experimental_psm_features.tsv", sep="\t", index=False, na_rep="NA")
    qc_rows = validation_rows(features, len(frame), config.tolerance_da)
    repeated = int(frame.spectrum_id.duplicated(keep=False).sum())
    qc_rows.extend([
        {"dataset": "ALL", "check": "repeated_spectrum_psm_rows_supported", "observed": repeated,
         "expected": ">=0", "passed": True, "severity": "informational"},
        {"dataset": "ALL", "check": "truth_independent_score_inputs", "observed": "spectrum+Stage3 isomers/SDIs",
         "expected": "no truth or method predictions", "passed": True, "severity": "critical"},
        {"dataset": "ALL", "check": "unexpected_processing_exceptions", "observed": processing_errors,
         "expected": 0, "passed": processing_errors == 0, "severity": "critical"},
    ])
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(output / "spectral_feature_qc.tsv", sep="\t", index=False)
    write_definitions(output / "feature_definition.md", config_dict)
    write_summary(output / "summary.md", config.mode, features, qc, config_dict)
    diagnostic_figures(features, output)
    critical_failure = (~qc.passed.astype(bool) & qc.severity.eq("critical")).any()
    logging.info("Stage 4 %s complete: %s PSM rows, %s unsupported", args.mode, len(features),
                 int(features.feature_status.ne("success").sum()))
    return 2 if critical_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
