#!/usr/bin/env python3
"""Prepare truth-free inference manifests shared by nine localization tools."""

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
import hashlib
import os
from pathlib import Path


ROOT = DATA
DEFAULT_PACKAGE = ROOT / "results/PXD023665/benchmark_inputs/published_maxquant_candidates"
DEFAULT_OUTPUT = ROOT / "results/PXD023665/nine_tools/inference"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def oxidation_sites(value: str) -> str:
    records = json.loads(value or "[]")
    positions = []
    for record in records:
        if record.get("name") != "Oxidation":
            raise ValueError(f"Unsupported modification: {record}")
        positions.append(int(record["position"]))
    return ";".join(map(str, positions))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--freeze", type=Path, help="Select the exact frozen spectrum cohort; never copy truth labels")
    parser.add_argument("--verify", action="store_true", help="Validate existing files without writing")
    args = parser.parse_args()

    psms = read_tsv(args.package / "common/psm_manifest.tsv")
    candidates = read_tsv(args.package / "common/candidate_manifest.tsv")
    package_psms = len(psms)
    if args.freeze:
        frozen = read_tsv(args.freeze)
        frozen_ids = [row["spectrum_id"] for row in frozen]
        if not frozen_ids or len(set(frozen_ids)) != len(frozen_ids):
            raise ValueError("Frozen spectrum IDs must be nonempty and unique")
        package_by_spectrum = {row["spectrum_id"]: row for row in psms}
        if len(package_by_spectrum) != len(psms):
            raise ValueError("Duplicate package spectrum IDs")
        for row in frozen:
            source = package_by_spectrum.get(row["spectrum_id"])
            if source is None:
                raise ValueError(f"Frozen spectrum missing from package: {row['spectrum_id']}")
            for key in ("peptide_sequence", "charge", "candidate_sites"):
                if row[key] != source[key]:
                    raise ValueError(f"Frozen/package {key} mismatch: {row['spectrum_id']}")
            if int(row["candidate_count"]) != int(source["candidate_combination_count"]):
                raise ValueError(f"Frozen/package candidate count mismatch: {row['spectrum_id']}")
        psms = [package_by_spectrum[sid] for sid in frozen_ids]
        selected_psms = {row["benchmark_psm_id"] for row in psms}
        candidates = [row for row in candidates if row["benchmark_psm_id"] in selected_psms]
    assets = {row["raw_file"]: row for row in read_tsv(args.package / "common/run_assets.tsv")}
    psm_by_id = {row["benchmark_psm_id"]: row for row in psms}
    if len(psm_by_id) != len(psms) or len({row["spectrum_id"] for row in psms}) != len(psms):
        raise ValueError("PSM identifiers are not unique")

    benchmark_rows = []
    split_rows = []
    for row in psms:
        asset = assets[row["raw_file"]]
        benchmark_rows.append({
            "psm_id": row["benchmark_psm_id"],
            "search_psm_id": row["benchmark_psm_id"],
            "spectrum_id": row["spectrum_id"],
            "raw_file": row["raw_file"],
            "run_id": asset["run_id"],
            "native_scan": row["native_scan"],
            "peptide_sequence": row["peptide_sequence"],
            "charge": row["charge"],
            "precursor_mz": row["precursor_mz"],
            "retention_time_min": row["retention_time_min"],
            "candidate_sites": row["candidate_sites"],
            "candidate_count": row["candidate_combination_count"],
            "candidate_STY_count": row["candidate_site_count"],
            "n_phospho": row["n_phospho"],
            "oxidation_sites": oxidation_sites(row["other_modifications"]),
            "split": "all",
        })
        split_rows.append({
            "psm_id": row["benchmark_psm_id"],
            "spectrum_id": row["spectrum_id"],
            "split": "all",
        })

    candidate_rows = []
    phosdetect_rows = []
    for row in candidates:
        psm = psm_by_id[row["benchmark_psm_id"]]
        run_id = assets[psm["raw_file"]]["run_id"]
        sites = [int(value) for value in row["candidate_sites"].split(";") if value]
        sequence = row["peptide_sequence"]
        detect = "".join(
            residue.lower() if position in sites else residue
            for position, residue in enumerate(sequence, 1)
        )
        base = {
            "candidate_id": row["candidate_id"],
            "psm_id": row["benchmark_psm_id"],
            "search_psm_id": row["benchmark_psm_id"],
            "spectrum_id": row["spectrum_id"],
            "run_id": run_id,
            "split": "all",
            "sequence": sequence,
            "peptide_sequence": sequence,
            "candidate_sites": row["candidate_sites"],
            "modified_sequence_proforma": row["modified_sequence_proforma"],
            "charge": row["charge"],
            "phosdetect_peptide": detect,
        }
        candidate_rows.append(base)
        phosdetect_rows.append(base)

    expected = sum(int(row["candidate_count"]) for row in benchmark_rows)
    if len(candidate_rows) != expected or len({row["candidate_id"] for row in candidate_rows}) != expected:
        raise ValueError("Candidate enumeration is incomplete or non-unique")

    benchmark_fields = list(benchmark_rows[0])
    candidate_fields = list(candidate_rows[0])
    tables = {
        "benchmark_psm.tsv": (benchmark_rows, benchmark_fields),
        "split_manifest.tsv": (split_rows, list(split_rows[0])),
        "candidate_manifest.tsv": (candidate_rows, candidate_fields),
        "phossight_candidate_manifest.tsv": (phosdetect_rows, candidate_fields),
    }
    if args.verify:
        for name, (rows, _) in tables.items():
            if read_tsv(args.output_dir / name) != rows:
                raise ValueError(f"Stale or invalid inference table: {args.output_dir / name}")
    else:
        for name, (rows, fields) in tables.items():
            write_tsv(args.output_dir / name, rows, fields)
    metadata = {
        "dataset": psms[0]["dataset"],
        "mode": "truth_free_frozen_pretrained_inference",
        "psms": len(benchmark_rows),
        "candidates": len(candidate_rows),
        "runs": len(assets),
        "independent_localization_truth_available": False,
        "training_allowed": False,
        "package_psms": package_psms,
        "package": str(args.package.resolve()),
        "freeze": str(args.freeze.resolve()) if args.freeze else None,
        "freeze_sha256": hashlib.sha256(args.freeze.read_bytes()).hexdigest() if args.freeze else None,
        "source_sha256": {
            name: hashlib.sha256((args.package / "common" / name).read_bytes()).hexdigest()
            for name in ("psm_manifest.tsv", "candidate_manifest.tsv", "run_assets.tsv")
        },
    }
    if args.verify:
        saved = json.loads((args.output_dir / "preparation_manifest.json").read_text())
        if saved != metadata:
            raise ValueError("Inference preparation metadata/source hashes changed")
    else:
        (args.output_dir / "preparation_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
