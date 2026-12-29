#!/usr/bin/env python3
"""Build truth-blind common manifests for localization-tool input adapters."""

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
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path


ROOT = DATA
DEFAULT_BENCHMARK = ROOT / "results/PXD000138/formal/data/main_localization_benchmark.tsv"
DEFAULT_SPECTRUM_INDEX = ROOT / "results/PXD000138/formal/data/spectrum_index.tsv"
DEFAULT_OUTPUT = ROOT / "results/PXD000138/benchmark_inputs/andromeda_exploratory"

PSM_FIELDS = [
    "benchmark_psm_id",
    "spectrum_id",
    "dataset",
    "raw_file",
    "native_scan",
    "peptide_sequence",
    "charge",
    "precursor_mz",
    "n_phospho",
    "candidate_sites",
    "candidate_site_count",
    "candidate_combination_count",
    "other_modifications",
    "fragmentation",
    "retention_time_min",
    "identification_engine",
    "identification_score",
    "identification_pep",
    "identification_qvalue",
    "identification_branch",
    "identification_cohort",
    "source_psm_id",
]

CANDIDATE_FIELDS = [
    "candidate_id",
    "benchmark_psm_id",
    "spectrum_id",
    "candidate_rank",
    "candidate_sites",
    "modified_sequence_proforma",
    "peptide_sequence",
    "charge",
    "n_phospho",
    "other_modifications",
]

SPECTRUM_FIELDS = [
    "spectrum_id",
    "raw_file",
    "native_scan",
    "title",
    "retention_time_seconds",
    "precursor_mz",
    "precursor_charge",
    "peak_count",
    "source_mgf",
]

RUN_FIELDS = [
    "raw_file",
    "run_id",
    "raw_path",
    "raw_available",
    "mgf_path",
    "mgf_available",
    "mzml_path",
    "mzml_available",
    "indexed_mzml_path",
    "indexed_mzml_available",
    "metadata_path",
    "metadata_available",
    "fragmentation_method",
    "acquisition_method",
    "normalized_collision_energy",
    "collision_energy_source",
]

ENGINE_AUDIT_FIELDS = [
    "benchmark_psm_id",
    "spectrum_id",
    "identification_engine",
    "engine_phosphosites",
    "source_modified_sequence",
    "source_localization_disagreement",
]

FORBIDDEN_RUNTIME_FIELD_PARTS = (
    "truth",
    "ground_truth",
    "designed_phosphosite",
    "actual_run_library",
    "localization_disagreement",
    "engine_phosphosite",
)

MODIFIED_TOKEN_RE = re.compile(r"([A-Z])(?:\(([^)]+)\))?")


def read_tsv(path: Path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def write_tsv(path: Path, rows, fields: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def natural_run_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", Path(value).stem)
    )


def parse_positions(value: str) -> tuple[int, ...]:
    if value is None or not str(value).strip():
        return ()
    return tuple(int(float(item)) for item in str(value).split(";") if item)


def parse_other_modifications(sequence: str, modified_sequence: str) -> tuple[int, ...]:
    tokens = MODIFIED_TOKEN_RE.findall(str(modified_sequence).strip("_"))
    reconstructed = "".join(residue for residue, _ in tokens)
    if reconstructed != sequence:
        raise ValueError(
            f"modified sequence does not reconstruct peptide: {modified_sequence} != {sequence}"
        )
    oxidation_sites = []
    unsupported = []
    for position, (residue, modification) in enumerate(tokens, 1):
        normalized = modification.strip().lower()
        if normalized == "ox":
            if residue != "M":
                raise ValueError(f"oxidation at non-M position {position}")
            oxidation_sites.append(position)
        elif normalized not in {"", "ph"}:
            unsupported.append(f"{position}:{modification}")
    if unsupported:
        raise ValueError("unsupported modifications: " + ",".join(unsupported))
    return tuple(oxidation_sites)


def encode_other_modifications(oxidation_sites: tuple[int, ...]) -> str:
    return json.dumps(
        [
            {"position": position, "name": "Oxidation"}
            for position in oxidation_sites
        ],
        separators=(",", ":"),
    )


def modified_sequence_proforma(
    sequence: str, phospho_sites: tuple[int, ...], oxidation_sites: tuple[int, ...]
) -> str:
    phospho = set(phospho_sites)
    oxidation = set(oxidation_sites)
    result = []
    for position, residue in enumerate(sequence, 1):
        result.append(residue)
        if position in oxidation:
            result.append("[UNIMOD:35]")
        if position in phospho:
            result.append("[UNIMOD:21]")
    return "".join(result)


def dataset_from_spectrum_id(spectrum_id: str) -> str:
    return spectrum_id.split(":", 1)[0]


def read_key_value_metadata(path: Path) -> dict[str, str]:
    values = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def collision_energy_from_method(acquisition_method: str) -> tuple[str, str]:
    match = re.search(r"(?:^|[_-])CE(\d+(?:\.\d+)?)", acquisition_method, re.I)
    if match is None:
        return "", "unavailable"
    value = float(match.group(1)) / 100.0
    return f"{value:.6g}", "device_acquisition_method_filename"


def validate_runtime_fields(fields: list[str]) -> None:
    for field in fields:
        lowered = field.lower()
        if any(part in lowered for part in FORBIDDEN_RUNTIME_FIELD_PARTS):
            raise ValueError(f"runtime field leaks evaluation/search localization data: {field}")


def tool_requirements() -> list[dict[str, str]]:
    return [
        {
            "method": "phosphoRS",
            "psm_manifest": "required",
            "mgf": "required",
            "raw": "not_required",
            "mzml": "not_required",
            "retention_time": "not_required",
            "collision_energy": "not_required",
            "target_decoy": "not_required_for_localization",
            "derived_product": "phosphoRS XML with embedded peaks",
        },
        {
            "method": "AScorePro",
            "psm_manifest": "required",
            "mgf": "not_used",
            "raw": "optional_supported_by_upstream",
            "mzml": "required_for_benchmark",
            "retention_time": "not_required",
            "collision_energy": "not_required",
            "target_decoy": "not_required_for_localization",
            "derived_product": "peptides.tsv and options.json",
        },
        {
            "method": "PTMProphet",
            "psm_manifest": "required",
            "mgf": "not_used",
            "raw": "not_required",
            "mzml": "required_indexed",
            "retention_time": "not_required",
            "collision_energy": "not_required",
            "target_decoy": "not_required_after_psm_freeze",
            "derived_product": "canonical pepXML and indexed mzML",
        },
        {
            "method": "DeepFLR",
            "psm_manifest": "required",
            "mgf": "required",
            "raw": "not_required",
            "mzml": "not_required",
            "retention_time": "not_model_input",
            "collision_energy": "not_model_input",
            "target_decoy": "required_for_native_flr_only",
            "derived_product": "candidate-specific 36-channel observed-ion tensors",
        },
        {
            "method": "PhosSight",
            "psm_manifest": "required",
            "mgf": "required",
            "raw": "required_by_native_workflow",
            "mzml": "not_required",
            "retention_time": "required",
            "collision_energy": "model_component_dependent",
            "target_decoy": "required_for_pga_and_percolator",
            "derived_product": "engine feature matrix and component candidate tables",
        },
        {
            "method": "Prosit-PTM",
            "psm_manifest": "required",
            "mgf": "required",
            "raw": "not_required",
            "mzml": "not_required",
            "retention_time": "not_required",
            "collision_energy": "required",
            "target_decoy": "not_required_for_candidate_ranking",
            "derived_product": "candidate-specific 174-channel observed-ion tensors",
        },
    ]


TOOL_REQUIREMENT_FIELDS = list(tool_requirements()[0])


def prepare(args: argparse.Namespace) -> dict:
    validate_runtime_fields(PSM_FIELDS)
    validate_runtime_fields(CANDIDATE_FIELDS)
    output = args.output_dir.resolve()
    common_dir = output / "common"
    audit_dir = output / "audit"
    psm_rows = []
    candidate_rows = []
    engine_audit_rows = []
    requested_spectra = set()
    seen_psm_ids = set()
    reason_counts = Counter()

    for source in read_tsv(args.benchmark):
        psm_id = source["psm_id"]
        if psm_id in seen_psm_ids:
            raise ValueError(f"duplicate psm_id: {psm_id}")
        seen_psm_ids.add(psm_id)
        sequence = source["sequence"]
        candidate_sites = parse_positions(source["candidate_STY_sites"])
        expected_sites = tuple(
            position for position, residue in enumerate(sequence, 1) if residue in "STY"
        )
        n_phospho = int(float(source["phospho_count"]))
        expected_combinations = (
            math.comb(len(candidate_sites), n_phospho)
            if 0 <= n_phospho <= len(candidate_sites)
            else 0
        )
        if candidate_sites != expected_sites:
            raise ValueError(f"candidate sites are not all STY for {psm_id}")
        if expected_combinations != int(float(source["candidate_combination_count"])):
            raise ValueError(f"candidate count mismatch for {psm_id}")
        oxidation_sites = parse_other_modifications(sequence, source["modified_sequence"])
        other_modifications = encode_other_modifications(oxidation_sites)
        spectrum_id = source["spectrum_id"]
        requested_spectra.add(spectrum_id)
        psm_rows.append(
            {
                "benchmark_psm_id": psm_id,
                "spectrum_id": spectrum_id,
                "dataset": dataset_from_spectrum_id(spectrum_id),
                "raw_file": source["raw_file"],
                "native_scan": int(float(source["scan_number"])),
                "peptide_sequence": sequence,
                "charge": int(float(source["charge"])),
                "precursor_mz": source["precursor_mz"],
                "n_phospho": n_phospho,
                "candidate_sites": ";".join(map(str, candidate_sites)),
                "candidate_site_count": len(candidate_sites),
                "candidate_combination_count": expected_combinations,
                "other_modifications": other_modifications,
                "fragmentation": source.get("fragmentation") or "HCD",
                "retention_time_min": source.get("retention_time", ""),
                "identification_engine": args.engine,
                "identification_score": source.get("search_score", ""),
                "identification_pep": source.get("pep", ""),
                "identification_qvalue": source.get("psm_qvalue", ""),
                "identification_branch": source.get("identification_branch", ""),
                "identification_cohort": args.cohort,
                "source_psm_id": psm_id,
            }
        )
        engine_audit_rows.append(
            {
                "benchmark_psm_id": psm_id,
                "spectrum_id": spectrum_id,
                "identification_engine": args.engine,
                "engine_phosphosites": source.get("engine_phosphosites", ""),
                "source_modified_sequence": source.get("modified_sequence", ""),
                "source_localization_disagreement": source.get(
                    "localization_disagreement", ""
                ),
            }
        )
        for rank, sites in enumerate(
            itertools.combinations(candidate_sites, n_phospho), 1
        ):
            candidate_id = f"{psm_id}|sites={','.join(map(str, sites))}"
            candidate_rows.append(
                {
                    "candidate_id": candidate_id,
                    "benchmark_psm_id": psm_id,
                    "spectrum_id": spectrum_id,
                    "candidate_rank": rank,
                    "candidate_sites": ";".join(map(str, sites)),
                    "modified_sequence_proforma": modified_sequence_proforma(
                        sequence, sites, oxidation_sites
                    ),
                    "peptide_sequence": sequence,
                    "charge": int(float(source["charge"])),
                    "n_phospho": n_phospho,
                    "other_modifications": other_modifications,
                }
            )
        reason_counts["input_psm"] += 1
        reason_counts["candidate"] += expected_combinations

    spectrum_rows = []
    found_spectra = set()
    mgf_by_run: dict[str, str] = {}
    for row in read_tsv(args.spectrum_index):
        spectrum_id = row["spectrum_id"]
        if spectrum_id not in requested_spectra:
            continue
        found_spectra.add(spectrum_id)
        mgf_by_run.setdefault(row["raw_file"], row["source_mgf"])
        spectrum_rows.append(
            {
                "spectrum_id": spectrum_id,
                "raw_file": row["raw_file"],
                "native_scan": row["scan_number"],
                "title": row["title"],
                "retention_time_seconds": row["rt_seconds"],
                "precursor_mz": row["precursor_mz"],
                "precursor_charge": row["precursor_charge"],
                "peak_count": row["peak_count"],
                "source_mgf": row["source_mgf"],
            }
        )
    missing_spectra = requested_spectra - found_spectra
    if missing_spectra:
        sample = sorted(missing_spectra)[:10]
        raise ValueError(f"{len(missing_spectra)} benchmark spectra absent from index: {sample}")

    run_assets = getattr(args, "run_assets", None)
    if run_assets is not None:
        supplied = {row["raw_file"]: row for row in read_tsv(run_assets)}
        missing_assets = set(mgf_by_run) - set(supplied)
        if missing_assets:
            raise ValueError(f"run asset rows missing: {sorted(missing_assets)}")
        run_rows = []
        for raw_file in sorted(mgf_by_run, key=natural_run_key):
            row = {field: supplied[raw_file].get(field, "") for field in RUN_FIELDS}
            if Path(row["mgf_path"]).resolve() != Path(mgf_by_run[raw_file]).resolve():
                raise ValueError(f"MGF path mismatch for {raw_file}")
            run_rows.append(row)
    else:
        run_rows = []
        for raw_file in sorted(mgf_by_run, key=natural_run_key):
            run_id = Path(raw_file).stem
            raw_path = ROOT / "data/PXD000138" / raw_file
            mgf_path = Path(mgf_by_run[raw_file])
            mzml_path = ROOT / "results/PXD000138/formal/spectra" / run_id / f"{run_id}.mzML"
            indexed_path = (
                ROOT
                / "results/PXD000138/formal/spectra"
                / run_id
                / f"{run_id}.indexed.mzML"
            )
            metadata_path = (
                ROOT
                / "results/PXD000138/formal/spectra"
                / run_id
                / f"{run_id}-metadata.txt"
            )
            metadata = read_key_value_metadata(metadata_path)
            acquisition_method = metadata.get("Device acquisition method", "")
            collision_energy, collision_energy_source = collision_energy_from_method(
                acquisition_method
            )
            run_rows.append(
                {
                    "raw_file": raw_file,
                    "run_id": run_id,
                    "raw_path": str(raw_path.resolve()),
                    "raw_available": raw_path.is_file(),
                    "mgf_path": str(mgf_path.resolve()),
                    "mgf_available": mgf_path.is_file(),
                    "mzml_path": str(mzml_path.resolve()),
                    "mzml_available": mzml_path.is_file(),
                    "indexed_mzml_path": str(indexed_path.resolve()),
                    "indexed_mzml_available": indexed_path.is_file(),
                    "metadata_path": str(metadata_path.resolve()),
                    "metadata_available": metadata_path.is_file(),
                    "fragmentation_method": metadata.get("Fragmentation types", ""),
                    "acquisition_method": acquisition_method,
                    "normalized_collision_energy": collision_energy,
                    "collision_energy_source": collision_energy_source,
                }
            )

    per_run_counts = {}
    psm_by_run = {}
    candidate_by_run = {}
    spectrum_by_run = {}
    for row in psm_rows:
        psm_by_run.setdefault(row["raw_file"], []).append(row)
    psm_run_by_id = {row["benchmark_psm_id"]: row["raw_file"] for row in psm_rows}
    for row in candidate_rows:
        raw_file = psm_run_by_id[row["benchmark_psm_id"]]
        candidate_by_run.setdefault(raw_file, []).append(row)
    for row in spectrum_rows:
        spectrum_by_run.setdefault(row["raw_file"], []).append(row)
    for raw_file in sorted(psm_by_run, key=natural_run_key):
        run_id = Path(raw_file).stem
        run_dir = common_dir / "runs" / run_id
        per_run_counts[run_id] = {
            "psms": write_tsv(run_dir / "psm_manifest.tsv", psm_by_run[raw_file], PSM_FIELDS),
            "candidates": write_tsv(
                run_dir / "candidate_manifest.tsv",
                candidate_by_run.get(raw_file, []),
                CANDIDATE_FIELDS,
            ),
            "spectra": write_tsv(
                run_dir / "spectrum_manifest.tsv",
                spectrum_by_run.get(raw_file, []),
                SPECTRUM_FIELDS,
            ),
        }

    counts = {
        "psms": write_tsv(common_dir / "psm_manifest.tsv", psm_rows, PSM_FIELDS),
        "candidates": write_tsv(
            common_dir / "candidate_manifest.tsv", candidate_rows, CANDIDATE_FIELDS
        ),
        "spectra": write_tsv(
            common_dir / "spectrum_manifest.tsv", spectrum_rows, SPECTRUM_FIELDS
        ),
        "runs": write_tsv(common_dir / "run_assets.tsv", run_rows, RUN_FIELDS),
        "engine_audit": write_tsv(
            audit_dir / "engine_localization.tsv", engine_audit_rows, ENGINE_AUDIT_FIELDS
        ),
        "tool_requirements": write_tsv(
            common_dir / "tool_input_requirements.tsv",
            tool_requirements(),
            TOOL_REQUIREMENT_FIELDS,
        ),
    }
    summary = {
        "status": "passed",
        "benchmark_source": str(args.benchmark.resolve()),
        "spectrum_index_source": str(args.spectrum_index.resolve()),
        "identification_engine": args.engine,
        "identification_cohort": args.cohort,
        "truth_fields_in_runtime_manifests": False,
        "counts": counts,
        "asset_availability": {
            "raw_runs": sum(str(row["raw_available"]).lower() == "true" for row in run_rows),
            "mgf_runs": sum(str(row["mgf_available"]).lower() == "true" for row in run_rows),
            "mzml_runs": sum(str(row["mzml_available"]).lower() == "true" for row in run_rows),
            "indexed_mzml_runs": sum(
                str(row["indexed_mzml_available"]).lower() == "true" for row in run_rows
            ),
            "metadata_runs": sum(
                str(row["metadata_available"]).lower() == "true" for row in run_rows
            ),
            "collision_energy_runs": sum(
                bool(row["normalized_collision_energy"]) for row in run_rows
            ),
        },
        "per_run_counts": per_run_counts,
        "next_required_products": [
            "per-run mzML and indexed mzML for AScorePro/PTMProphet",
            "candidate-specific experimental ion matching for DeepFLR and Prosit-PTM",
            "MSFragger target/decoy PSM normalization and engine-cohort merge",
            "PhosSight engine-specific feature matrices with genuine decoys",
        ],
    }
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--spectrum-index", type=Path, default=DEFAULT_SPECTRUM_INDEX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--run-assets",
        type=Path,
        help="Optional RUN_FIELDS TSV for datasets outside PXD000138",
    )
    parser.add_argument("--engine", default="Andromeda")
    parser.add_argument("--cohort", default="andromeda_exploratory")
    summary = prepare(parser.parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

