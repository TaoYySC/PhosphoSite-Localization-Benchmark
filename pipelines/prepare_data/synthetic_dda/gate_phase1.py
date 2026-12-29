#!/usr/bin/env python3
"""Phase 1 truth/scan gate for synthetic DDA preprocess.

Fail or hold → exit 2 and write phase1_gate.json; callers must not start Phase 2+.
Acquisition-incomplete datasets (e.g. still downloading) stay hold.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA
from pipelines.prepare_data.synthetic_dda.config import load_dataset, resolve_path

ROOT = DATA


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _receipt_ok(raw_path: Path) -> tuple[bool, str]:
    if not raw_path.is_file() or raw_path.stat().st_size <= 0:
        return False, "missing_or_empty_raw"
    receipts = sorted(raw_path.parent.glob(raw_path.name + ".download-*.receipt.json"))
    if not receipts:
        # PXD000759 direct route writes network-fixed receipts after checksum repair.
        fixed = raw_path.parent / (raw_path.name + ".network-fixed.receipt.json")
        if fixed.is_file():
            receipts = [fixed]
        else:
            receipts = sorted(raw_path.parent.glob(raw_path.name + "*.receipt.json"))
    if not receipts:
        # Allow pre-placed RAW without receipt if size > 1 MiB (manual/mirror).
        if raw_path.stat().st_size >= 1_000_000:
            return True, "raw_present_no_receipt"
        return False, "missing_receipt"
    try:
        payload = json.loads(receipts[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"invalid_receipt:{error}"
    expected = int(payload.get("file_size") or 0)
    actual = raw_path.stat().st_size
    if expected and actual != expected:
        return False, f"size_mismatch:expected={expected}:actual={actual}"
    return True, str(payload.get("source_verification") or "receipt_ok")


def check_acquisition(cfg: dict[str, Any]) -> dict[str, Any]:
    status = str(cfg.get("acquisition_status") or "unknown")
    if status in {"downloading", "incomplete"}:
        return {
            "ok": False,
            "status": status,
            "detail": "acquisition_incomplete_defer_preprocess",
            "runs": [],
        }
    runs_out = []
    ok = True
    for run in cfg.get("runs") or []:
        raw = resolve_path(cfg, run["raw_path"])
        ready, detail = _receipt_ok(raw)
        runs_out.append(
            {
                "run_id": run.get("run_id"),
                "raw_path": str(raw),
                "ready": ready,
                "detail": detail,
                "size": raw.stat().st_size if raw.is_file() else 0,
            }
        )
        ok = ok and ready
    if not (cfg.get("runs") or []):
        ok = False
        detail = "no_runs_configured"
    else:
        detail = "all_runs_ready" if ok else "one_or_more_runs_not_ready"
    return {"ok": ok, "status": "ready" if ok else status, "detail": detail, "runs": runs_out}


def gate_pxd028601(cfg: dict[str, Any]) -> dict[str, Any]:
    phase1 = cfg.get("phase1") or {}
    chain_path = resolve_path(cfg, phase1["native_truth_chain"])
    stats_path = resolve_path(cfg, phase1["statistics_json"])
    presence_path = resolve_path(cfg, phase1["presence_tsv"])
    rows = _read_tsv(chain_path)
    qualified = [r for r in rows if r.get("cohort_status") == "SOURCE_QUALIFIED"]
    validated = [
        r
        for r in qualified
        if r.get("native_mapping_status") == "VALIDATED"
        and str(r.get("scan_number") or "").isdigit()
        and str(r.get("charge") or "").isdigit()
    ]
    forms = sorted({r.get("peptide_sequence") or "" for r in validated if r.get("peptide_sequence")})
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    presence = _read_tsv(presence_path) if presence_path.is_file() else []
    presence_nr = sum(
        1
        for r in presence
        if str(r.get("scan_number") or "").upper() in {"", "NR"}
        or str(r.get("direct_DDA_presence") or "").upper() == "UNRESOLVED"
    )
    min_q = int(phase1.get("min_source_qualified") or 1)
    need_forms = int(phase1.get("require_design_forms_covered") or 7)
    passed = len(validated) >= min_q and len(forms) >= need_forms
    return {
        "policy": phase1.get("pass_policy"),
        "passed": passed,
        "source_qualified_rows": len(qualified),
        "validated_scan_charge_rows": len(validated),
        "design_forms_covered": len(forms),
        "design_forms": forms,
        "presence_tsv_unresolved_or_nr": presence_nr,
        "presence_tsv_note": (
            "legacy presence TSV remains NR/UNRESOLVED; round5 native chain is authoritative"
        ),
        "statistics": stats,
        "evidence_paths": {
            "native_truth_chain": str(chain_path),
            "statistics_json": str(stats_path),
            "presence_tsv": str(presence_path),
        },
        "decision_reason": (
            "SOURCE_QUALIFIED_NATIVE_SUBSET"
            if passed
            else "insufficient_validated_SOURCE_QUALIFIED_scan_charge_evidence"
        ),
    }


def gate_validation_subset(cfg: dict[str, Any], *, default_label: str, denominator_note: str) -> dict[str, Any]:
    phase1 = cfg.get("phase1") or {}
    path = resolve_path(cfg, phase1["validation_tsv"])
    rows = _read_tsv(path)
    label = str(phase1.get("subset_label") or default_label)
    exclude = set(phase1.get("exclude_statuses") or [])
    qualified = [
        r
        for r in rows
        if r.get("validation_status") == label and r.get("validation_status") not in exclude
    ]
    with_scan = [
        r
        for r in qualified
        if str(r.get("scan_number") or "").isdigit() and str(r.get("charge") or "").isdigit()
    ]
    # Optional: restrict to configured run raw files
    allowed_raws = {run.get("raw_file") for run in (cfg.get("runs") or []) if run.get("raw_file")}
    if allowed_raws:
        with_scan = [r for r in with_scan if (r.get("raw_file") or "") in allowed_raws]
    min_q = int(phase1.get("min_source_qualified") or 1)
    passed = len(with_scan) >= min_q
    raw_counts = Counter(r.get("raw_file") or "" for r in with_scan)
    return {
        "policy": label,
        "passed": passed,
        "subset_rows": len(qualified),
        "validated_scan_charge_rows": len(with_scan),
        "raw_file_counts": dict(raw_counts),
        "configured_run_raw_files": sorted(allowed_raws),
        "evidence_paths": {"validation_tsv": str(path)},
        "decision_reason": label if passed else f"insufficient_{label}_scan_charge_evidence",
        "denominator_note": denominator_note,
    }


def gate_pxd006722(cfg: dict[str, Any]) -> dict[str, Any]:
    return gate_validation_subset(
        cfg,
        default_label="SOURCE_QUALIFIED_LIBRARY_SUBSET",
        denominator_note=(
            "Subset pass only; full 5-file DDA cohort denominator is declared at Phase 4 freeze "
            "after MSFragger, not from library representatives alone."
        ),
    )


def gate_pxd007058(cfg: dict[str, Any]) -> dict[str, Any]:
    return gate_validation_subset(
        cfg,
        default_label="SOURCE_QUALIFIED_SUBSET",
        denominator_note=(
            "HCDOT SOURCE_QUALIFIED_SUBSET only; 200 CONTRACT_CHEMISTRY_REVIEW rows and "
            "non-HCDOT chemistries are excluded from this denominator."
        ),
    )


def gate_pxd004573(cfg: dict[str, Any]) -> dict[str, Any]:
    return gate_validation_subset(
        cfg,
        default_label="SOURCE_QUALIFIED_SUBSET",
        denominator_note=(
            "Deposited TripleTOF PEAK mzXML subset only (20121219_DP_ppeps_plate_mixes_c_75); "
            "pepXML→mzXML scan/charge validated. CONTRACT_CHEMISTRY_REVIEW excluded. "
            "Local IDA Pmix WIFF and SWATH are not in this denominator; no matching WIFF was "
            "deposited for this plate-mix run."
        ),
    )


def gate_pxd014525(cfg: dict[str, Any]) -> dict[str, Any]:
    return gate_validation_subset(
        cfg,
        default_label="SOURCE_QUALIFIED_SUBSET",
        denominator_note=(
            "PhosTest DDA MSFragger q<0.01 PSMs joined to manufacturer-locked catalogs "
            "(JPT SpikeMix 52/54 + Sigma MSP1L S4/S7/S10). Deposited MaxQuant DDA archive "
            "and DeepFLR demo SigmaMix5 are not in this denominator."
        ),
    )


def gate_pxd013210(cfg: dict[str, Any]) -> dict[str, Any]:
    return gate_validation_subset(
        cfg,
        default_label="SOURCE_QUALIFIED_SUBSET",
        denominator_note=(
            "Original pepXML converted_scan on PRIDE-deposited mzML for run "
            "TTB20160722_ISBHJOMXX001872_r01 only. Native WIFF scan translation remains "
            "NOT_ESTABLISHED; msconvert not required when deposited PEAK mzML is used."
        ),
    )


def gate_pxd000759(cfg: dict[str, Any]) -> dict[str, Any]:
    return gate_validation_subset(
        cfg,
        default_label="SOURCE_QUALIFIED_SUBSET",
        denominator_note=(
            "Repository-audit Marx design sites joined to PXD032908 Comet PIN scan/charge "
            "on checksum-verified direct RAWs. RAW scan presence remains "
            "SCAN_NOT_RAW_VERIFIED; evidence stays NOT_PROMOTED for full accuracy claims. "
            "9 direct RAWs lack design-supported audit rows but are listed for convert."
        ),
    )


def gate_hold(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "policy": "HOLD",
        "passed": False,
        "decision_reason": "configured_phase1_status_hold",
        "notes": cfg.get("notes") or "",
    }


def evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    accession = cfg["accession"]
    acquisition = check_acquisition(cfg)
    configured = str(cfg.get("phase1_status") or "hold").lower()

    if configured == "hold" or not acquisition["ok"]:
        truth = gate_hold(cfg) if configured == "hold" else {
            "policy": (cfg.get("phase1") or {}).get("pass_policy") or "HOLD",
            "passed": False,
            "decision_reason": "acquisition_incomplete",
        }
        if not acquisition["ok"] and configured != "hold":
            # Still evaluate truth evidence for audit, but force hold.
            if accession == "PXD028601":
                truth = gate_pxd028601(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD006722":
                truth = gate_pxd006722(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD007058":
                truth = gate_pxd007058(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD008707":
                truth = gate_validation_subset(
                    cfg,
                    default_label="SOURCE_QUALIFIED_SUBSET",
                    denominator_note="charge-complete subset blocked by acquisition",
                )
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD004573":
                truth = gate_pxd004573(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD014525":
                truth = gate_pxd014525(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD013210":
                truth = gate_pxd013210(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
            elif accession == "PXD000759":
                truth = gate_pxd000759(cfg)
                truth["passed"] = False
                truth["decision_reason"] = "acquisition_incomplete"
        decision = "hold"
        exit_hint = "skip_phase2_plus"
    elif configured == "pass":
        truth = {"policy": "configured_pass", "passed": True, "decision_reason": "yaml_phase1_status_pass"}
        decision = "pass"
        exit_hint = "continue"
    elif accession == "PXD028601":
        truth = gate_pxd028601(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD006722":
        truth = gate_pxd006722(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD007058":
        truth = gate_pxd007058(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD008707":
        truth = gate_validation_subset(
            cfg,
            default_label="SOURCE_QUALIFIED_SUBSET",
            denominator_note=(
                "Charge-complete non-conflict subset on ready RAWs; localization probability "
                "is not an inclusion filter. Full chemistry/RAW cohort still incomplete."
            ),
        )
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD004573":
        truth = gate_pxd004573(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD014525":
        truth = gate_pxd014525(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD013210":
        truth = gate_pxd013210(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    elif accession == "PXD000759":
        truth = gate_pxd000759(cfg)
        decision = "pass" if truth["passed"] else "hold"
        exit_hint = "continue" if truth["passed"] else "skip_phase2_plus"
    else:
        truth = gate_hold(cfg)
        decision = "hold"
        exit_hint = "skip_phase2_plus"

    return {
        "accession": accession,
        "evaluated_at": _utcnow(),
        "configured_phase1_status": configured,
        "acquisition": acquisition,
        "truth_scan_gate": truth,
        "decision": decision,
        "exit_hint": exit_hint,
        "pilot": bool(cfg.get("pilot")),
    }


def write_gate(result: dict[str, Any], root: Path) -> Path:
    out_dir = root / "results" / result["accession"] / "preprocess"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "phase1_gate.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession", help="PXD accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--allow-hold-exit-zero",
        action="store_true",
        help="Exit 0 even on hold (for status sweeps); default exit 2 on hold/fail",
    )
    args = parser.parse_args()
    cfg = load_dataset(args.accession, root=args.root.resolve())
    result = evaluate(cfg)
    path = write_gate(result, args.root.resolve())
    print(json.dumps({"gate_path": str(path), **result}, indent=2))
    if result["decision"] == "pass":
        return 0
    return 0 if args.allow_hold_exit_zero else 2


if __name__ == "__main__":
    raise SystemExit(main())
