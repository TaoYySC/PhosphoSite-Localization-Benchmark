#!/usr/bin/env python3
"""Write results/synthetic_dda_preprocess/status.tsv for all eight datasets."""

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
import json
from pathlib import Path

from pipelines.prepare_data.synthetic_dda import EIGHT_DATASETS
from pipelines.prepare_data.synthetic_dda.config import load_dataset

ROOT = DATA
FIELDS = [
    "accession",
    "pilot",
    "acquisition_status",
    "phase1_status",
    "pipeline_status",
    "frozen_psms",
    "package_ready",
    "andromeda_smoke",
    "notes",
]


def infer_row(root: Path, accession: str) -> dict[str, str]:
    cfg = load_dataset(accession, root=root)
    gate_path = root / "results" / accession / "preprocess" / "phase1_gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
    decision = gate.get("decision") or str(cfg.get("phase1_status") or "hold")
    acq = str(cfg.get("acquisition_status") or "")
    if gate.get("acquisition") and decision == "pass":
        acq = gate["acquisition"].get("status") or acq

    frozen = root / "results" / accession / "dl_benchmark_v1" / "benchmark_psm.tsv"
    freeze_manifest = root / "results" / accession / "dl_benchmark_v1" / "freeze_manifest.json"
    package = root / "results" / accession / "benchmark_inputs" / "msfragger_primary" / "common" / "psm_manifest.tsv"
    andromeda = list(
        (root / "results" / "Andromeda" / accession).glob("*/standardized_predictions.tsv")
    )
    frozen_psms = ""
    if freeze_manifest.is_file():
        frozen_psms = str(json.loads(freeze_manifest.read_text()).get("frozen_psm_count", ""))
    elif frozen.is_file():
        frozen_psms = str(max(0, sum(1 for _ in frozen.open()) - 1))

    yaml_notes = str(cfg.get("notes") or "").strip().replace("\n", " ")
    if acq in {"downloading", "incomplete"} and decision != "pass":
        pipeline = "hold"
        notes = yaml_notes or "acquisition pending; preprocess deferred"
    elif decision != "pass":
        pipeline = "hold"
        reason = (gate.get("truth_scan_gate") or {}).get("decision_reason") or ""
        if reason in {"", "configured_phase1_status_hold"} and yaml_notes:
            notes = yaml_notes
        else:
            notes = reason or yaml_notes or "phase1_hold"
    elif andromeda:
        pipeline = "tools_done"
        notes = "andromeda smoke present"
    elif package.is_file() and frozen.is_file():
        pipeline = "frozen"
        notes = "package ready; tools pending/partial"
    elif frozen.is_file():
        pipeline = "frozen"
        notes = "cohort frozen"
    else:
        pipeline = "phase1_pass"
        notes = "phase1 pass; downstream pending"

    return {
        "accession": accession,
        "pilot": "true" if cfg.get("pilot") else "false",
        "acquisition_status": acq,
        "phase1_status": decision if decision in {"pass", "hold"} else str(decision),
        "pipeline_status": pipeline,
        "frozen_psms": frozen_psms,
        "package_ready": "true" if package.is_file() else "false",
        "andromeda_smoke": "true" if andromeda else "false",
        "notes": notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "results/synthetic_dda_preprocess/status.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [infer_row(root, acc) for acc in EIGHT_DATASETS]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
