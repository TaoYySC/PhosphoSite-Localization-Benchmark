#!/usr/bin/env python3
"""Evaluate frozen campaign outputs without modifying inference or native results.

Only previously frozen explicit truth is authoritative. Literature contracts are
cross-checked and exported as pending evidence, never silently promoted to truth.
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

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.run_localizers.audit_campaign import ROOT, CAMPAIGN, DATASETS, METHODS, freeze_for, read_tsv, atomic_text

OUT = ROOT / "results/nine_method_benchmark/evaluation_v1"
NA = None
POLICY = {
    "scope": "Frozen 10-dataset campaign; PXD031171 published 3-run subset; MaxQuant is Andromeda adapter",
    "truth": "PXD000138 frozen truth and PXD031171 explicit evaluation_truth: unique_truth, multiple_same_truth, or multiple_constructs_same_truth (multiple constructs agree on one site set). Other sources pending independent physical-PSM/source validation, not used as official truth.",
    "full_input": "All frozen PSMs, including unsupported, invalid and unknown truth",
    "method_evaluable": "Verified truth plus finite confidence, legal complete exported top set and supported inference",
    "common_evaluable": "Intersection of method_evaluable over all nine methods within each dataset",
    "tie_break": "Highest score then lowest numeric site tuple, without truth. Native top sets retained. DeepMS2 rank/zero-delta group avoids CSV rounding artifacts.",
    "tie_tolerance": "Preserve native declared sets; legacy near-tie diagnostics separate; no new rounding of confidence for FLR",
    "incomplete_ties": "LuciPHOr2 delta=0 exposes only top two; if >2 candidates, full top set cannot be proven. Excluded from strict deterministic evaluation with explicit reason.",
    "unique_accuracy": "Correct / evaluable with exactly one distinct highest-scoring phosphosite set",
    "expected_accuracy": "Mean of 1/k when truth equals one of k distinct tied phosphosite sets, otherwise zero; not optimistic membership",
    "full_input_correct_yield": "Correct deterministic calls / all input PSMs only when all input truth is verified; otherwise NA, with known-correct lower bound separately",
    "psm_flr": "Retrospective truth error fraction in descending native confidence prefixes, all equal-confidence PSMs enter together; largest qualifying prefix at 1/5/10%; not a prospective FDR guarantee",
    "site_identity": "(dataset, stripped peptide sequence, 1-based residue position); collapses charge/run/oxidation, not protein/genome coordinates",
    "site_metrics": "Predicted deterministic sites among truth-evaluable PSMs; true-site universe is all verified frozen truth in dataset; exact site-set overlap allows partial multi-site credit",
    "site_flr": "Each distinct peptide site uses maximum supporting PSM confidence; equal-score sites enter together; compare against verified dataset true-site universe",
    "error_distance": "For incorrect complete PSM calls, mean absolute distance between sorted predicted and true positions, then mean/median across PSMs",
    "runtime": "Deferred separate controlled experiment; this evaluation does not create or impute timing values",
    "status": "Preliminary evaluation; reported candidate/source issues are not repaired by this script",
}


def sites(value):
    if value is None or str(value) in {"", "nan", "None"}:
        return ()
    return tuple(sorted(int(s) for s in str(value).split(";") if s))


def top_sets(value, n_phospho=1):
    if not value:
        return []
    groups = str(value).split("|") if "|" in str(value) or n_phospho > 1 else str(value).split(";")
    return sorted(set(sites(g) for g in groups if g))


def first_number(row, keys):
    for key in keys:
        if row.get(key) not in (None, "", "nan", "NA"):
            value = float(row[key])
            return value if math.isfinite(value) else None
    return None


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def threshold_prefix(scores, correct, alpha):
    """Return largest empirical-FLR-valid prefix; never split equal scores."""
    if not scores:
        return None
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    accepted = good = best_n = best_good = 0
    threshold = None
    for i, index in enumerate(order):
        accepted += 1
        good += int(correct[index])
        if i + 1 < len(order) and scores[order[i + 1]] == scores[index]:
            continue
        if (accepted - good) / accepted <= alpha:
            best_n, best_good, threshold = accepted, good, scores[index]
    return {"accepted": best_n, "correct": best_good, "incorrect": best_n - best_good,
            "threshold": threshold, "empirical_flr": fraction(best_n - best_good, best_n)}


def truth_credit(top, truth):
    return (1 / len(top)) if top and truth in top else 0.0


def validate_sites(values, psm):
    allowed = set(sites(psm["candidate_sites"]))
    count = int(psm.get("n_phospho") or 1)
    return bool(values) and all(len(s) == count and len(set(s)) == count and set(s) <= allowed
        and all(psm["peptide_sequence"][p - 1] in "STY" for p in s) for s in values)


def trusted_truth(status, truth, psm):
    return status in {"unique_truth", "multiple_same_truth", "multiple_constructs_same_truth"} and validate_sites([truth], psm)


def write_csv(name, records):
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / name, index=False, na_rep="NA")
    return frame


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_truth(ds, frozen):
    truth_source = freeze_for(ds) if ds == "PXD000138" else ROOT / "results/PXD031171/formal/benchmark/evaluation_truth.tsv"
    authoritative = {}
    if ds in {"PXD000138", "PXD031171"}:
        for row in read_tsv(truth_source):
            key = row["psm_id"]
            if key in authoritative:
                raise ValueError(f"Duplicate authoritative truth: {key}")
            authoritative[key] = row
    evidence_dir = ROOT / f"data/{ds}/ground_truth/literature_round2"
    labels = defaultdict(list)
    contracts = defaultdict(list)
    for name, target in [("evaluation_labels.tsv", labels), ("common_candidate_contract.tsv", contracts)]:
        path = evidence_dir / name
        if path.is_file():
            for row in read_tsv(path):
                target[row["psm_id"]].append(row)
    rows = []
    for psm in frozen:
        pid = psm["psm_id"]
        record = {"dataset": ds, "psm_id": pid, "spectrum_id": psm["spectrum_id"],
            "truth_sites": "", "truth_verified": False, "truth_status": "missing_verified_physical_psm_truth",
            "truth_source": "", "pending_source_truth_sites": "", "pending_contract_matches": False}
        if pid in authoritative:
            source = authoritative[pid]
            status = source.get("truth_status") or source.get("truth_mapping_status")
            truth = sites(source.get("truth_sites") or source.get("ground_truth_site"))
            sequence = source.get("sequence") or source.get("peptide_sequence")
            if sequence != psm["peptide_sequence"] or source.get("spectrum_id") != psm["spectrum_id"]:
                raise ValueError(f"Authoritative truth physical identity mismatch: {pid}")
            valid = trusted_truth(status, truth, psm)
            record.update(truth_sites=";".join(map(str, truth)) if valid else "", truth_verified=valid,
                truth_status="verified_frozen_truth" if valid else "invalid_or_ambiguous_authoritative_truth",
                truth_source=str(truth_source))
        else:
            # Exact spectrum ID; do not assume vendor WIFF and mzML scans match.
            key = psm["spectrum_id"]
            candidates = {sites(r["true_phospho_sites"]) for r in labels[key]}
            matching = [r for r in contracts[key] if r["raw_file"] == psm["raw_file"]
                and str(r["scan_number"]) == str(psm["native_scan"])
                and int(r["charge"]) == int(psm["charge"])
                and r["peptide_sequence"] == psm["peptide_sequence"]]
            if candidates:
                record.update(pending_source_truth_sites="|".join(";".join(map(str, s)) for s in sorted(candidates)),
                    pending_contract_matches=bool(matching), truth_source=str(evidence_dir / "evaluation_labels.tsv"),
                    truth_status="pending_independent_source_and_modification_validation" if matching else "source_contract_physical_identity_unverified")
        rows.append(record)
    return rows


def normalize(ds, method, frozen):
    path = next(CAMPAIGN / ds / method / name for name in ("standardized_predictions.tsv", "localization_summary.tsv")
                if (CAMPAIGN / ds / method / name).is_file())
    by_id = {r["psm_id"]: r for r in frozen}
    by_spectrum = {r["spectrum_id"]: r for r in frozen}
    deepms2 = {r["psm_id"]: r for r in read_tsv(OUT / "deepms2_audit" / ds / "psm_tie_view.tsv")} if method == "DeepMS2-phospho" else {}
    normalized, seen = [], set()
    for raw in read_tsv(path):
        psm = by_id.get(raw.get("psm_id")) or by_spectrum.get(raw.get("spectrum_id"))
        if psm is None or psm["psm_id"] in seen:
            raise ValueError(f"Unmapped or duplicated prediction: {ds}/{method}")
        pid = psm["psm_id"]
        seen.add(pid)
        unsupported = str(raw.get("supported", "true")).lower() == "false"
        n_phospho = int(psm.get("n_phospho") or 1)
        top = top_sets(raw.get("top_isoform_sets") or raw.get("predicted_sites"), n_phospho)
        count = int(raw.get("top_tie_count") or raw.get("tie_count") or len(top) or 0)
        complete = len(top) == count
        confidence_keys = {
            "PhosphoRS": ["probability_margin"], "AScorePro": ["top_score"],
            "PTMProphet": ["probability_margin"], "LuciPHOr2": ["raw_score"],
            "DeepFLR": ["score_margin"], "PhosSight": ["score_margin"],
            "DeepMS2-phospho": ["raw_score"], "DeepRescore2": ["raw_score"], "MaxQuant": ["raw_score"],
        }[method]
        confidence = first_number(raw, confidence_keys)
        reason = raw.get("failure_reason") or raw.get("reason_code") or ""
        if method == "DeepMS2-phospho" and not unsupported:
            view = deepms2[pid]
            top = top_sets(view["native_top_sites"], n_phospho)
            count, complete = len(top), True
        elif method == "LuciPHOr2" and confidence == 0:
            top = sorted(set(tuple(i + 1 for i, c in enumerate(raw[key]) if c in "sty")
                for key in ("predictedPep1", "predictedPep2")))
            complete = int(psm["candidate_count"]) == len(top)
            count = len(top)
            if not complete:
                reason = "incomplete_native_top_tie_set"
        elif method in {"PhosphoRS", "PTMProphet", "DeepFLR", "PhosSight"} and count > 1:
            # Exported margin can skip tied top candidates; true top-vs-second is zero.
            confidence = 0.0
        legal = validate_sites(top, psm)
        declared_failure = str(raw.get("successfully_predicted", "true")).lower() == "false"
        recoverable_tie = reason in {"tied_top_score", "tied_top_probability"}
        valid = not unsupported and legal and complete and confidence is not None and (not declared_failure or recoverable_tie)
        state = "unsupported" if unsupported else ("valid_tied" if count > 1 else "valid_unique") if valid else "invalid_or_unresolved"
        observed = first_number(raw, ["scored_candidate_count", "observed_candidate_count", "observed_site_count",
            "candidate_count_scored", "candidate_count"])
        if method == "DeepMS2-phospho" and not unsupported:
            observed = float(deepms2[pid]["candidate_count_observed"])
        normalized.append({"dataset": ds, "method": method, "psm_id": pid, "spectrum_id": psm["spectrum_id"],
            "peptide_sequence": psm["peptide_sequence"], "charge": int(psm["charge"]),
            "n_phospho": n_phospho,
            "predicted_sites": ";".join(map(str, min(top))) if valid else "",
            "top_isoform_sets": "|".join(";".join(map(str, s)) for s in top),
            "tie_count": count, "tie_set_complete": complete, "confidence": confidence,
            "confidence_source": confidence_keys[0], "prediction_valid": valid, "prediction_state": state,
            "native_failure_reason": raw.get("failure_reason") or raw.get("reason_code") or "",
            "evaluation_reason": reason if not valid else "", "candidate_count_expected": int(psm["candidate_count"]),
            "candidate_count_observed": observed, "native_source": str(path.resolve())})
    if seen != set(by_id):
        raise ValueError(f"Missing frozen predictions: {ds}/{method}")
    return normalized, path


def site_key(row, position):
    return row["dataset"], row["peptide_sequence"], position


def calculate(ds, method, rows, true_universe, full_n, truth_n):
    valid = [r for r in rows if r["prediction_valid"]]
    evaluable = [r for r in valid if r["truth_verified"]]
    unique = [r for r in evaluable if r["tie_count"] == 1]
    common = [r for r in evaluable if r["common_evaluable"]]
    n_correct = sum(r["is_correct"] for r in evaluable)
    truth_known_correct = n_correct if truth_n else None
    stats = {"dataset": ds, "method": method, "input_psms": full_n, "verified_truth_psms": truth_n,
        "truth_coverage": fraction(truth_n, full_n), "valid_prediction_psms": len(valid),
        "evaluable_psms": len(evaluable), "common_evaluable_psms": len(common),
        "correct_psms": truth_known_correct, "incorrect_psms": len(evaluable) - n_correct if truth_n else None,
        "missing_or_invalid_psms": sum(r["prediction_state"] == "invalid_or_unresolved" for r in rows),
        "unsupported_psms": sum(r["prediction_state"] == "unsupported" for r in rows),
        "unverified_truth_psms": full_n - truth_n, "unique_evaluable_psms": len(unique),
        "top1_accuracy": fraction(n_correct, len(evaluable)),
        "common_cohort_accuracy": fraction(sum(r["is_correct"] for r in common), len(common)),
        "full_input_correct_localization_yield": fraction(n_correct, full_n) if truth_n == full_n else None,
        "known_correct_full_input_lower_bound": fraction(n_correct, full_n) if truth_n else None,
        "truth_subset_correct_yield": fraction(n_correct, truth_n),
        "unique_localization_accuracy": fraction(sum(r["is_correct"] for r in unique), len(unique)),
        "tie_aware_expected_accuracy": fraction(sum(r["expected_correct_credit"] for r in evaluable), len(evaluable)),
        "optimistic_truth_in_ties_accuracy": fraction(sum(r["truth_in_top_set"] for r in evaluable), len(evaluable)),
        "localization_coverage": fraction(len(valid), full_n),
        "tied_prediction_psms": sum(r["tie_count"] > 1 for r in valid),
        "tied_localization_rate": fraction(sum(r["tie_count"] > 1 for r in valid), len(valid)),
        "candidate_coverage": fraction(sum(min(r["candidate_count_observed"], r["candidate_count_expected"])
            for r in rows if r["candidate_count_observed"] is not None), sum(r["candidate_count_expected"] for r in rows))
            if all(r["candidate_count_observed"] is not None for r in rows) else None,
        "candidate_coverage_reason": "native counts only; expanded modification space pending" if method == "DeepMS2-phospho" else "NA if native candidate counts unavailable",
        "metrics_status": "PRELIMINARY_VERIFIED_TRUTH" if truth_n else "TRUTH_BLOCKED_COVERAGE_ONLY",
        "na_reason": "" if truth_n else "no_promoted_independent_physical_psm_truth",
    }
    distances = [np.mean(np.abs(np.array(sites(r["predicted_sites"])) - np.array(sites(r["truth_sites"]))))
        for r in evaluable if not r["is_correct"]]
    stats.update(mean_error_distance=float(np.mean(distances)) if distances else None,
                 median_error_distance=float(np.median(distances)) if distances else None)
    flr_rows = []
    for alpha in (.01, .05, .10):
        result = threshold_prefix([r["confidence"] for r in evaluable], [r["is_correct"] for r in evaluable], alpha)
        flr_rows.append({"dataset": ds, "method": method, "level": "PSM", "target_flr": alpha,
            "accepted": result["accepted"] if result else None, "correct": result["correct"] if result else None,
            "incorrect": result["incorrect"] if result else None, "threshold": result["threshold"] if result else None,
            "observed_flr": result["empirical_flr"] if result else None,
            "retention_evaluable": fraction(result["accepted"], len(evaluable)) if result else None,
            "retention_full_input": fraction(result["accepted"], full_n) if result and truth_n == full_n else None,
            "correct_site_recall": None, "na_reason": "" if result else "no_truth_evaluable_predictions"})
    evidence = {}
    for row in evaluable:
        for position in sites(row["predicted_sites"]):
            key = site_key(row, position)
            evidence[key] = max(evidence.get(key, -math.inf), row["confidence"])
    predicted = set(evidence)
    correct_sites = len(predicted & true_universe)
    precision, recall = fraction(correct_sites, len(predicted)), fraction(correct_sites, len(true_universe))
    site_stats = {"dataset": ds, "method": method, "site_identity": "dataset|peptide_sequence|position",
        "true_unique_sites": len(true_universe) if truth_n else None, "predicted_unique_sites": len(predicted) if evaluable else None,
        "correct_unique_sites": correct_sites if evaluable else None,
        "incorrect_unique_sites": len(predicted - true_universe) if evaluable else None,
        "site_precision": precision, "site_recall": recall,
        "site_f1": 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else (0.0 if precision == 0 and recall == 0 else None),
        "na_reason": "" if truth_n else "no_verified_truth_site_universe"}
    for alpha in (.01, .05):
        keys = list(evidence)
        result = threshold_prefix([evidence[k] for k in keys], [k in true_universe for k in keys], alpha)
        flr_rows.append({"dataset": ds, "method": method, "level": "SITE", "target_flr": alpha,
            "accepted": result["accepted"] if result else None, "correct": result["correct"] if result else None,
            "incorrect": result["incorrect"] if result else None, "threshold": result["threshold"] if result else None,
            "observed_flr": result["empirical_flr"] if result else None,
            "retention_evaluable": fraction(result["accepted"], len(predicted)) if result else None,
            "retention_full_input": None, "correct_site_recall": fraction(result["correct"], len(true_universe)) if result else None,
            "na_reason": "" if result else "no_truth_evaluable_sites"})
    return stats, site_stats, flr_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_text(OUT / "evaluation_policy.json", json.dumps(POLICY, indent=2) + "\n")
    metrics, site_metrics, flr_metrics, truth_summaries, failures, configs, issues = [], [], [], [], [], [], []
    for ds in DATASETS:
        frozen = read_tsv(freeze_for(ds))
        truth = build_truth(ds, frozen)
        truth_lookup = {r["psm_id"]: r for r in truth}
        truth_n = sum(r["truth_verified"] for r in truth)
        truth_inputs = {r["truth_source"] for r in truth if r["truth_source"]}
        truth_hashes = {p: file_hash(Path(p)) for p in sorted(truth_inputs)}
        if truth_n < len(frozen):
            issues.append({"dataset": ds, "method": "ALL", "issue": "unverified_frozen_psm_truth",
                "affected_psms": len(frozen) - truth_n, "action": "reported_only_no_truth_promotion"})
        pd.DataFrame(truth).to_csv(OUT / f"{ds}_truth.tsv", sep="\t", index=False)
        truth_summaries.append({"dataset": ds, "input_psms": len(frozen), "verified_truth_psms": truth_n,
            "pending_exact_contract_psms": sum(r["pending_contract_matches"] for r in truth),
            "truth_status_counts": json.dumps(dict(Counter(r["truth_status"] for r in truth)))})
        cells = {}
        common_ids = {r["psm_id"] for r in truth if r["truth_verified"]}
        for method in METHODS:
            rows, source = normalize(ds, method, frozen)
            for row in rows:
                t = truth_lookup[row["psm_id"]]
                row.update(truth_sites=t["truth_sites"], truth_verified=t["truth_verified"], truth_status=t["truth_status"])
                row["method_evaluable"] = row["prediction_valid"] and row["truth_verified"]
                row["is_correct"] = sites(row["predicted_sites"]) == sites(row["truth_sites"]) if row["method_evaluable"] else None
                top = top_sets(row["top_isoform_sets"], row["n_phospho"])
                row["expected_correct_credit"] = truth_credit(top, sites(row["truth_sites"])) if row["method_evaluable"] else None
                row["truth_in_top_set"] = sites(row["truth_sites"]) in top if row["method_evaluable"] else None
            cells[method] = rows
            common_ids &= {r["psm_id"] for r in rows if r["method_evaluable"]}
            configs.append({"dataset": ds, "method": method, "source": str(source.resolve()),
                "source_sha256": file_hash(source), "freeze_sha256": file_hash(freeze_for(ds)),
                "truth_source_sha256": truth_hashes,
                "evaluation_script_sha256": file_hash(Path(__file__)), "policy_sha256": file_hash(OUT / "evaluation_policy.json")})
        universe = {site_key({**p, "dataset": ds}, position) for p in frozen
            if truth_lookup[p["psm_id"]]["truth_verified"] for position in sites(truth_lookup[p["psm_id"]]["truth_sites"])}
        pd.DataFrame([{"dataset": ds, "psm_id": p["psm_id"], "full_input": True,
            "truth_verified": truth_lookup[p["psm_id"]]["truth_verified"],
            "common_evaluable": p["psm_id"] in common_ids} for p in frozen]).to_csv(
                OUT / f"{ds}_cohorts.tsv", sep="\t", index=False)
        for method, rows in cells.items():
            for row in rows:
                row["common_evaluable"] = row["psm_id"] in common_ids
                if not row["prediction_valid"]:
                    failures.append({k: row[k] for k in ("dataset", "method", "psm_id", "prediction_state", "evaluation_reason", "native_failure_reason")})
            stat, site, flr = calculate(ds, method, rows, universe, len(frozen), truth_n)
            metrics.append(stat); site_metrics.append(site); flr_metrics.extend(flr)
            target = OUT / "cells" / ds / method
            target.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(target / "psm_results.parquet", index=False)
            atomic_text(target / "run_config.json", json.dumps(configs[-len(METHODS) + METHODS.index(method)], indent=2) + "\n")
            if method == "AScorePro":
                tied = sum(r["tie_count"] == r["candidate_count_expected"] for r in rows)
                if tied == len(rows):
                    issues.append({"dataset": ds, "method": method, "issue": "all_input_psms_have_all_candidates_tied", "affected_psms": tied, "action": "reported_only_no_rerun"})
        print(f"{ds}: input={len(frozen)} verified_truth={truth_n} common={len(common_ids)}", flush=True)
    frame = write_csv("benchmark_metrics.csv", metrics)
    write_csv("benchmark_site_recovery.csv", site_metrics)
    write_csv("benchmark_flr_retention.csv", flr_metrics)
    write_csv("truth_coverage_audit.csv", truth_summaries)
    write_csv("benchmark_failures.csv", failures)
    write_csv("reported_issues.csv", issues)
    for name, column in [("accuracy", "common_cohort_accuracy"), ("coverage", "localization_coverage")]:
        frame.pivot(index="dataset", columns="method", values=column).reindex(DATASETS)[METHODS].to_csv(
            OUT / f"benchmark_{name}_matrix.csv", na_rep="NA")
    status = frame[["dataset", "method", "input_psms", "verified_truth_psms", "evaluable_psms", "metrics_status", "na_reason"]]
    status.to_csv(OUT / "benchmark_status.csv", index=False, na_rep="NA")
    summaries = []
    for method, group in frame.groupby("method", sort=False):
        total_n, valid_n = int(group.input_psms.sum()), int(group.valid_prediction_psms.sum())
        good = group[group.evaluable_psms > 0]
        summaries.append({"method": method, "datasets_total": len(group), "datasets_with_accuracy": len(good),
            "input_psms": total_n, "valid_prediction_psms": valid_n,
            "micro_localization_coverage": valid_n / total_n,
            "macro_top1_accuracy_available_datasets": good.top1_accuracy.mean() if len(good) else None,
            "micro_top1_accuracy_verified_psms": fraction(good.correct_psms.sum(), good.evaluable_psms.sum()),
            "macro_common_accuracy_available_datasets": good.common_cohort_accuracy.mean() if len(good) else None,
            "scope_warning": "Available verified-truth subsets only; not ten-dataset accuracy"})
    write_csv("benchmark_method_summary.csv", summaries)
    atomic_text(OUT / "evaluation_receipt.json", json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(),
        "cells": len(metrics), "datasets_with_verified_truth": sum(r["verified_truth_psms"] > 0 for r in truth_summaries),
        "complete_ten_dataset_evaluation": all(r["verified_truth_psms"] == r["input_psms"] for r in truth_summaries),
        "timing_experiment_started": False, "intermediate_export_phase_started": False,
        "configs": configs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
