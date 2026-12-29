#!/usr/bin/env python3
"""Audit actual localization outputs against frozen IDs, never feature/DONE markers."""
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
import csv
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = DATA
CAMPAIGN = ROOT / "results/nine_method_benchmark/campaign_v1"
DATASETS = ["PXD000138", "PXD031171", "PXD006722", "PXD007058", "PXD014525",
            "PXD028601", "PXD008707", "PXD013210", "PXD004573", "PXD000759"]
METHODS = ["PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "DeepFLR",
           "DeepMS2-phospho", "PhosSight", "DeepRescore2", "MaxQuant"]


def read_tsv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def freeze_for(ds):
    if ds == "PXD031171":
        return ROOT / f"results/{ds}/strict_frozen_zero_shot_fullcohort_v1/inference/benchmark_psm.tsv"
    return ROOT / f"results/{ds}/dl_benchmark_v1/benchmark_psm.tsv"


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(text)
    tmp.replace(path)


def audit_cell(ds, method, path=None):
    freeze_path = freeze_for(ds)
    frozen = read_tsv(freeze_path)
    by_psm = {r["psm_id"]: r for r in frozen}
    by_spectrum = {r["spectrum_id"]: r for r in frozen}
    if len(by_psm) != len(frozen) or len(by_spectrum) != len(frozen):
        raise ValueError(f"Nonunique frozen IDs: {ds}")
    directory = CAMPAIGN / ds / method
    if path is None:
        path = next((directory / name for name in
                     ("standardized_predictions.tsv", "localization_summary.tsv")
                     if (directory / name).is_file() and (directory / name).stat().st_size), None)
    report = {"dataset": ds, "method": method, "expected_psms": len(frozen),
              "freeze_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
              "path": str(path) if path else None, "passed": False,
              "state": "FEATURES_READY" if (directory / "percolator_features.tsv").is_file() else "MISSING"}
    if path is None:
        return report
    rows = read_tsv(path)
    seen = Counter()
    problems = Counter()
    examples = []
    failures = 0
    for row in rows:
        target = by_spectrum.get(row.get("spectrum_id")) or by_psm.get(row.get("psm_id"))
        error = None
        if target is None:
            problems["extra_or_unknown_id"] += 1
            continue
        sid = target["spectrum_id"]
        seen[sid] += 1
        # If both IDs are present, they must refer to the same frozen record.
        if row.get("psm_id") in by_psm and by_psm[row["psm_id"]]["spectrum_id"] != sid:
            error = "conflicting_ids"
        if row.get("peptide_sequence") and row["peptide_sequence"] != target["peptide_sequence"]:
            error = "peptide_mismatch"
        declared_failure = (row.get("successfully_predicted", "").lower() == "false"
                            or row.get("supported", "").lower() == "false"
                            or row.get("status", "").lower() in {"failed", "failure", "error", "unsupported", "missing"})
        sites = row.get("top_isoform_sets") or row.get("predicted_sites", "")
        if declared_failure:
            failures += 1
            if not (row.get("failure_reason") or row.get("reason_code")):
                error = "failure_without_reason"
        else:
            try:
                # Native summaries use | between tied isoforms, ; within an isoform.
                # Existing single-phospho neural summaries also use ; between ties.
                n_phospho = int(target.get("n_phospho", "1"))
                groups = sites.split("|") if "|" in sites else (
                    sites.split(";") if n_phospho == 1 else [sites])
                allowed = {int(s) for s in target["candidate_sites"].split(";")}
                for group in groups:
                    positions = [int(s) for s in group.split(";")]
                    if len(positions) != n_phospho or len(set(positions)) != n_phospho:
                        raise ValueError("wrong phospho count")
                    if not set(positions) <= allowed:
                        raise ValueError("site outside candidate space")
                    if any(target["peptide_sequence"][s - 1] not in "STY" for s in positions):
                        raise ValueError("not STY")
                score = next((row[k] for k in ("top_probability", "localization_probability", "top_score", "raw_score")
                              if row.get(k) not in (None, "")), None)
                if score is None or not math.isfinite(float(score)):
                    error = "missing_or_nonfinite_score"
            except (ValueError, IndexError):
                error = "illegal_or_missing_sites"
        if error:
            problems[error] += 1
            if len(examples) < 5:
                examples.append({"spectrum_id": sid, "error": error, "sites": sites})
    missing = set(by_spectrum) - set(seen)
    problems["missing_psms"] += len(missing)
    problems["duplicate_psms"] += sum(n - 1 for n in seen.values())
    problems = {k: v for k, v in problems.items() if v}
    if method == "PhosSight":
        metrics_path = Path(path).resolve().parent / "metrics.json"
        try:
            metrics = json.loads(metrics_path.read_text())
            if metrics.get("complete_phossight_fusion") is not True:
                problems["incomplete_phossight_fusion"] = 1
        except (OSError, ValueError):
            problems["missing_phossight_provenance"] = 1
    if method == "DeepRescore2" and ds in {"PXD004573", "PXD013210"}:
        corrected = CAMPAIGN / "preparation" / ds / "phossight_components/autort_candidate_scores.tsv"
        try:
            provenance = json.loads((Path(path).resolve().parent / "provenance.json").read_text())
            if (not corrected.is_file() or provenance.get("input_sha256", {}).get("autort_candidates")
                    != hashlib.sha256(corrected.read_bytes()).hexdigest()):
                problems["retention_time_features_need_refresh"] = 1
        except (OSError, ValueError):
            problems["retention_time_features_need_refresh"] = 1
    passed = not problems and len(rows) == len(frozen)
    failed_state = "NEEDS_FEATURE_REFRESH" if set(problems) == {"retention_time_features_need_refresh"} else "INVALID"
    report.update(rows=len(rows), covered_psms=len(seen), documented_failures=failures,
                  problems=problems, examples=examples, missing_examples=sorted(missing)[:5],
                  passed=passed, state=("OK_WITH_FAILURES" if failures else "OK") if passed else failed_state)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--source", type=Path, help="Audit a reuse candidate without promoting it")
    parser.add_argument("--check-cell", action="store_true", help="Read only; exit 0 only for a valid cell")
    parser.add_argument("--write", action="store_true", help="Write the complete audit and STATUS.tsv")
    args = parser.parse_args()
    if args.source and (not args.method or len(args.dataset or []) != 1):
        parser.error("--source requires exactly one --dataset and --method")
    if args.write and (args.dataset or args.method or args.source):
        parser.error("--write always audits all 90 cells")
    reports = [audit_cell(ds, method, args.source) for ds in (args.dataset or DATASETS)
               for method in ([args.method] if args.method else METHODS)]
    passed = all(r["passed"] for r in reports)
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), "passed": passed,
               "accepted_cells": sum(r["passed"] for r in reports), "total_cells": len(reports), "cells": reports}
    if args.write:
        atomic_text(CAMPAIGN / "OUTPUT_AUDIT.json", json.dumps(payload, indent=2) + "\n")
        by_key = {(r["dataset"], r["method"]): r for r in reports}
        lines = ["dataset\t" + "\t".join(METHODS) + "\tdenominator"]
        for ds in sorted(DATASETS):
            lines.append("\t".join([ds] + [by_key[ds, m]["state"] for m in METHODS]
                                   + [str(by_key[ds, METHODS[0]]["expected_psms"])]))
        atomic_text(CAMPAIGN / "STATUS.tsv", "\n".join(lines) + "\n")
    if not args.check_cell:
        print(json.dumps(payload, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
