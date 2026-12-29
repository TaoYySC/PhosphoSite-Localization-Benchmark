#!/usr/bin/env python3
"""Phase 4: freeze single-phospho + ≥2 STY-candidate denominator (138/031171 aligned).

Runtime manifest deliberately omits design-site truth columns.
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
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipelines.prepare_data.synthetic_dda.config import load_dataset, resolve_path

ROOT = DATA
PHOSPHO_RE = re.compile(r"(?:Phospho|STY)|\[\+?79\.9|\+80\.0|\[79\.966", re.I)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sty_sites(sequence: str) -> list[int]:
    return [i + 1 for i, aa in enumerate(sequence.upper()) if aa in {"S", "T", "Y"}]


def parse_phospho_sites_from_modified(mod: str, sequence: str) -> list[int]:
    """Best-effort parse of common modified-sequence notations."""
    sites: list[int] = []
    # MaxQuant-style _AAS(Phospho (STY))SAAQ_
    pos = 0
    i = 0
    body = mod.strip("_")
    while i < len(body):
        if body[i] == "(":
            close = body.find(")", i)
            token = body[i : close + 1]
            if "Phospho" in token or "STY" in token:
                sites.append(pos)
            i = close + 1
            continue
        if body[i] == "[":
            close = body.find("]", i)
            token = body[i : close + 1]
            if any(x in token for x in ("80", "79.9", "Phospho")):
                sites.append(pos)
            i = close + 1
            continue
        if body[i].isalpha():
            pos += 1
        i += 1
    if sites:
        return sites
    # Fallback: semicolon list in phospho_sites / predicted_sites fields handled by caller
    return []


def candidate_ok(sequence: str, phospho_count: int, charge: int, length_range, charge_range) -> bool:
    if phospho_count != 1:
        return False
    sites = sty_sites(sequence)
    if len(set(sites)) < 2:
        return False
    lo, hi = length_range
    if not (lo <= len(sequence) <= hi):
        return False
    clo, chi = charge_range
    if not (clo <= charge <= chi):
        return False
    return True


def load_msfragger_targets(path: Path, accession: str) -> list[dict[str, Any]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            sequence = (row.get("peptide_sequence") or row.get("peptide") or row.get("Sequence") or "").strip()
            if not sequence:
                continue
            raw_file = row.get("raw_file") or row.get("spectrum_file") or ""
            if raw_file and not raw_file.endswith(".raw"):
                raw_file = f"{Path(raw_file).stem}.raw"
            scan = int(float(row.get("native_scan") or row.get("scan") or row.get("scan_number") or 0))
            charge = int(float(row.get("charge") or 0))
            mod = row.get("modified_peptide") or row.get("original_modified_sequence") or ""
            phospho = parse_phospho_sites_from_modified(mod, sequence)
            if not phospho and row.get("phospho_count"):
                # positions may be in assigned_mod_sites / localization fields
                assigned = row.get("assigned_mod_sites") or row.get("predicted_sites") or ""
                phospho = [int(x) for x in re.findall(r"\d+", assigned)]
            phospho_count = int(row.get("phospho_count") or len(phospho) or 0)
            if phospho_count == 0 and PHOSPHO_RE.search(mod or ""):
                phospho_count = max(1, len(phospho))
            cand = sty_sites(sequence)
            rows.append(
                {
                    "psm_id": row.get("psm_id")
                    or f"{accession}:{raw_file}:scan={scan}:msfragger_primary",
                    "search_psm_id": row.get("search_psm_id") or row.get("psm_id") or "",
                    "spectrum_id": row.get("spectrum_id") or f"{accession}:{raw_file}:scan={scan}",
                    "raw_file": raw_file,
                    "run_id": Path(raw_file).stem if raw_file else "",
                    "native_scan": scan,
                    "peptide_sequence": sequence,
                    "charge": charge,
                    "precursor_mz": row.get("precursor_mz") or row.get("Exp Mass") or "",
                    "retention_time_min": row.get("retention_time_min") or row.get("retention_time") or "",
                    "candidate_sites": ";".join(map(str, cand)),
                    "candidate_count": len(cand),
                    "phospho_count": phospho_count,
                    "oxidation_sites": row.get("oxidation_sites") or "",
                    "source": "msfragger",
                }
            )
    return rows


def load_phase1_subset_fallback(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Optional smoke/fallback freeze from Phase1 SOURCE_QUALIFIED evidence.

    Used only when --allow-phase1-subset-freeze is set (Andromeda smoke before
    MSFragger finishes). Not the formal denominator.
    """
    accession = cfg["accession"]
    phase1 = cfg.get("phase1") or {}
    out: list[dict[str, Any]] = []
    if accession == "PXD028601":
        path = resolve_path(cfg, phase1["native_truth_chain"])
        for row in csv.DictReader(path.open(newline="", encoding="utf-8"), delimiter="\t"):
            if row.get("cohort_status") != "SOURCE_QUALIFIED":
                continue
            if row.get("native_mapping_status") != "VALIDATED":
                continue
            sequence = row["peptide_sequence"]
            scan = int(row["scan_number"])
            charge = int(row["charge"])
            phospho_count = int(float(row.get("phosphate_count") or 0))
            raw_file = row.get("raw_file") or "Synthetic-DDA.raw"
            cand = sty_sites(sequence)
            out.append(
                {
                    "psm_id": f"{accession}:{raw_file}:scan={scan}:phase1_subset",
                    "search_psm_id": row.get("psm_id") or "",
                    "spectrum_id": f"{accession}:{raw_file}:scan={scan}",
                    "raw_file": raw_file,
                    "run_id": Path(raw_file).stem,
                    "native_scan": scan,
                    "peptide_sequence": sequence,
                    "charge": charge,
                    "precursor_mz": row.get("native_mz") or row.get("source_mz") or "",
                    "retention_time_min": row.get("native_RT_minutes") or "",
                    "candidate_sites": ";".join(map(str, cand)),
                    "candidate_count": len(cand),
                    "phospho_count": phospho_count,
                    "oxidation_sites": "",
                    "source": "phase1_SOURCE_QUALIFIED_subset",
                }
            )
    elif accession in {
        "PXD006722",
        "PXD007058",
        "PXD008707",
        "PXD004573",
        "PXD014525",
        "PXD013210",
        "PXD000759",
    }:
        path = resolve_path(cfg, phase1["validation_tsv"])
        default = (
            "SOURCE_QUALIFIED_LIBRARY_SUBSET"
            if accession == "PXD006722"
            else "SOURCE_QUALIFIED_SUBSET"
        )
        label = str(phase1.get("subset_label") or default)
        allowed_raws = {run.get("raw_file") for run in (cfg.get("runs") or []) if run.get("raw_file")}
        for row in csv.DictReader(path.open(newline="", encoding="utf-8"), delimiter="\t"):
            if row.get("validation_status") != label:
                continue
            raw_file = row.get("raw_file") or ""
            if allowed_raws and raw_file not in allowed_raws:
                continue
            sequence = row["peptide_sequence"]
            scan = int(row["scan_number"])
            charge = int(row["charge"])
            site_field = row.get("phospho_sites") or row.get("true_reference_sites") or ""
            sites = [int(x) for x in site_field.split(";") if x]
            phospho_count = len(sites) if sites else 1
            cand = sty_sites(sequence)
            out.append(
                {
                    "psm_id": f"{accession}:{raw_file}:scan={scan}:phase1_subset",
                    "search_psm_id": row.get("record_id") or row.get("source_scope_row") or "",
                    "spectrum_id": f"{accession}:{raw_file}:scan={scan}",
                    "raw_file": raw_file,
                    "run_id": Path(raw_file).stem,
                    "native_scan": scan,
                    "peptide_sequence": sequence,
                    "charge": charge,
                    "precursor_mz": "",
                    "retention_time_min": "",
                    "candidate_sites": ";".join(map(str, cand)),
                    "candidate_count": len(cand),
                    "phospho_count": phospho_count,
                    "oxidation_sites": "",
                    "source": f"phase1_{label}",
                }
            )
    return out


RUNTIME_FIELDS = [
    "psm_id",
    "search_psm_id",
    "spectrum_id",
    "raw_file",
    "run_id",
    "native_scan",
    "peptide_sequence",
    "charge",
    "precursor_mz",
    "retention_time_min",
    "candidate_sites",
    "candidate_count",
    "oxidation_sites",
]


def freeze(cfg: dict[str, Any], source_psms: list[dict[str, Any]], label: str) -> dict[str, Any]:
    length_range = tuple(cfg.get("peptide_length") or [7, 30])
    charge_range = tuple(cfg.get("charge_range") or [2, 6])
    kept = []
    rejected: Counter[str] = Counter()
    for row in source_psms:
        sequence = row["peptide_sequence"]
        if candidate_ok(
            sequence,
            int(row["phospho_count"]),
            int(row["charge"]),
            length_range,
            charge_range,
        ):
            kept.append({k: row.get(k, "") for k in RUNTIME_FIELDS})
        else:
            key = (
                f"phospho={row['phospho_count']};"
                f"sty={row['candidate_count']};"
                f"len={len(sequence)};"
                f"z={row['charge']}"
            )
            rejected[key] += 1

    accession = cfg["accession"]
    out_dir = Path(cfg["_root"]) / "results" / accession / "dl_benchmark_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    psm_path = out_dir / "benchmark_psm.tsv"
    with psm_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUNTIME_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(kept)

    cand_path = out_dir / "candidate_manifest.tsv"
    cand_fields = ["psm_id", "candidate_sites", "candidate_count"]
    with cand_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cand_fields, delimiter="\t")
        writer.writeheader()
        for row in kept:
            writer.writerow({k: row[k] for k in cand_fields})

    manifest = {
        "accession": accession,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "filters": {
            "phospho_count": 1,
            "min_candidate_STY_sites": 2,
            "peptide_length": list(length_range),
            "charge_range": list(charge_range),
            "runtime_excludes_design_truth": True,
        },
        "input_psm_count": len(source_psms),
        "frozen_psm_count": len(kept),
        "reject_counts": dict(rejected),
        "benchmark_psm": str(psm_path),
        "benchmark_psm_sha256": sha256(psm_path),
        "candidate_manifest": str(cand_path),
        "candidate_manifest_sha256": sha256(cand_path),
        "truth_columns_in_runtime": False,
    }
    (out_dir / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--msfragger-psm",
        type=Path,
        help="Normalized MSFragger target PSM TSV (formal path)",
    )
    parser.add_argument(
        "--allow-phase1-subset-freeze",
        action="store_true",
        help="Smoke freeze from Phase1 SOURCE_QUALIFIED evidence (not formal denominator)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = load_dataset(args.accession, root=root)
    gate = root / "results" / args.accession / "preprocess" / "phase1_gate.json"
    if gate.is_file():
        decision = json.loads(gate.read_text()).get("decision")
        if decision != "pass":
            print(json.dumps({"skipped": True, "reason": f"phase1={decision}"}))
            return 0

    if args.msfragger_psm:
        source = load_msfragger_targets(args.msfragger_psm.resolve(), args.accession)
        label = "msfragger_primary_single_phospho_STY_ge2"
    elif args.allow_phase1_subset_freeze:
        source = load_phase1_subset_fallback(cfg)
        label = "phase1_subset_smoke_NOT_formal_denominator"
    else:
        default = (
            root
            / "results"
            / args.accession
            / "formal/unified_search/normalized/msfragger_psm_qvalue_lt_0.01.tsv"
        )
        if not default.is_file():
            raise SystemExit(
                f"Missing MSFragger PSM table: {default}. "
                "Pass --msfragger-psm or --allow-phase1-subset-freeze for smoke."
            )
        source = load_msfragger_targets(default, args.accession)
        label = "msfragger_primary_single_phospho_STY_ge2"

    manifest = freeze(cfg, source, label)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
