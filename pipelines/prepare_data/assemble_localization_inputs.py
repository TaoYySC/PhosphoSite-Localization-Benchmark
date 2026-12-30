#!/usr/bin/env python3
"""Assemble localization inputs from the current preprocess products.

Writes the per-dataset tables that the native localization runner reads:
benchmark_psm.tsv, verified_truth.tsv, common/psm_manifest.tsv,
common/candidate_manifest.tsv and common/run_assets.tsv.

Reference sites are joined only into verified_truth.tsv and the evaluation
cohort. Runtime scoring tables do not contain truth columns.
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
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = DATA
OUT = ROOT / "results/nine_method_benchmark/manuscript_prepared_inputs"
DATASETS = [
    "PXD000138",
    "PXD031171",
    "PXD007058",
    "PXD014525",
    "PXD028601",
    "PXD008707",
    "PXD013210",
    "PXD000759",
]
ADDITIONAL = DATASETS[2:]
MASS = {"Oxidation": 15.994915, "Carbamidomethyl": 57.021464}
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
    "benchmark_psm_id",
    "dataset",
    "n_phospho",
    "candidate_site_count",
    "candidate_combination_count",
    "other_modifications",
    "fragmentation",
    "identification_engine",
    "identification_score",
    "identification_pep",
    "identification_qvalue",
    "identification_branch",
    "identification_cohort",
    "source_psm_id",
    "input_version",
    "split",
    "synthetic_family_component",
]
TRUTH_FIELDS = [
    "dataset",
    "psm_id",
    "raw_file",
    "native_scan",
    "charge",
    "peptide_sequence",
    "n_phospho",
    "truth_validity",
    "truth_status",
    "true_phospho_sites",
    "truth_evidence_level",
    "truth_source",
]
CANDIDATE_FIELDS = [
    "candidate_id",
    "psm_id",
    "spectrum_id",
    "peptide_sequence",
    "charge",
    "candidate_sites",
    "n_phospho",
    "other_modifications",
]
ASSET_FIELDS = [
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
EVAL_FIELDS = [
    "psm_id",
    "raw_file",
    "native_scan",
    "scan_number",
    "peptide_sequence",
    "sequence",
    "charge",
    "truth_sites",
    "ground_truth_site",
]
TRUTH_TABLES = {
    "PXD007058": ROOT / "tools/synthetic_dda_mapping_validation/PXD007058_every_recovered_scan_validation.tsv",
    "PXD014525": ROOT / "results/synthetic_dda_preprocess/resolution/PXD014525_SOURCE_QUALIFIED_SUBSET.tsv",
    "PXD028601": ROOT / "tools/synthetic_dda_mapping_validation/resolution_round5/PXD028601_native_truth_chain.tsv",
    "PXD008707": ROOT / "results/synthetic_dda_preprocess/resolution/PXD008707_SOURCE_QUALIFIED_SUBSET_ready_raws.tsv",
    "PXD013210": ROOT / "results/synthetic_dda_preprocess/resolution/PXD013210_SOURCE_QUALIFIED_DEPOSITED_MZML_SUBSET.tsv",
    "PXD000759": ROOT / "results/synthetic_dda_preprocess/resolution/PXD000759_SOURCE_QUALIFIED_SUBSET.tsv",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def raw_name(value: str) -> str:
    name = Path(str(value)).name
    return name if name.endswith(".raw") else f"{Path(name).stem}.raw"


def run_id_of(row: dict[str, str]) -> str:
    if row.get("run_id"):
        return str(row["run_id"])
    return Path(raw_name(row["raw_file"])).stem


def sty_sites(sequence: str) -> list[int]:
    return [index for index, residue in enumerate(sequence, 1) if residue in "STY"]


def unique_site(value: object) -> str:
    sites = [part for part in re.split(r"[;|,]", str(value or "")) if part and part not in {"nan", "None"}]
    uniq = sorted({str(int(float(part))) for part in sites})
    return uniq[0] if len(uniq) == 1 else ""


def oxidation_mods(sequence: str, oxidation_sites: str) -> list[dict[str, object]]:
    mods = []
    for part in str(oxidation_sites or "").split(";"):
        if not part:
            continue
        position = int(part)
        mods.append(
            {
                "position": position,
                "residue": sequence[position - 1],
                "name": "Oxidation",
                "mass_delta": MASS["Oxidation"],
            }
        )
    return mods


def mods_from_mass_positions(sequence: str, text: str) -> tuple[list[dict[str, object]], str]:
    mods = []
    oxidation = []
    for position, residue, delta in re.findall(r"(\d+)([A-Z]):([-+\d.]+)", text or ""):
        position_i = int(position)
        delta_f = float(delta)
        if residue in "STY" and abs(delta_f - 79.966331) < 0.02:
            continue
        if residue == "M" and abs(delta_f - MASS["Oxidation"]) < 0.02:
            mods.append({"position": position_i, "residue": "M", "name": "Oxidation", "mass_delta": MASS["Oxidation"]})
            oxidation.append(str(position_i))
        elif residue == "C" and abs(delta_f - MASS["Carbamidomethyl"]) < 0.02:
            mods.append(
                {
                    "position": position_i,
                    "residue": "C",
                    "name": "Carbamidomethyl",
                    "mass_delta": MASS["Carbamidomethyl"],
                }
            )
    return mods, ";".join(oxidation)


def mods_from_tokens(sequence: str, modified: str) -> tuple[list[dict[str, object]], str]:
    text = str(modified or "")
    mods = []
    oxidation = []
    residue = 0
    index = 0
    body = text.strip("_")
    while index < len(body):
        char = body[index]
        if char.isalpha():
            residue += 1
            index += 1
            while index < len(body) and body[index] in "[(":
                close = "]" if body[index] == "[" else ")"
                end = body.find(close, index)
                token = body[index + 1 : end]
                index = end + 1
                lowered = token.lower()
                if lowered in {"ox", "oxidation"} or (re.fullmatch(r"[-+\d.]+", token) and abs(float(token) - MASS["Oxidation"]) < 0.02):
                    mods.append({"position": residue, "residue": sequence[residue - 1], "name": "Oxidation", "mass_delta": MASS["Oxidation"]})
                    oxidation.append(str(residue))
                elif "carbamidomethyl" in lowered or (re.fullmatch(r"[-+\d.]+", token) and abs(float(token) - MASS["Carbamidomethyl"]) < 0.02):
                    mods.append(
                        {
                            "position": residue,
                            "residue": sequence[residue - 1],
                            "name": "Carbamidomethyl",
                            "mass_delta": MASS["Carbamidomethyl"],
                        }
                    )
        else:
            index += 1
    return mods, ";".join(oxidation)


def normalize_mods(sequence: str, mods: list[dict[str, object]]) -> list[dict[str, object]]:
    normalized = []
    for mod in mods:
        name = str(mod.get("name") or "")
        position = int(mod.get("position") or mod.get("position_1based") or 0)
        if name not in MASS or not 1 <= position <= len(sequence):
            continue
        normalized.append(
            {
                "position": position,
                "residue": sequence[position - 1],
                "name": name,
                "mass_delta": float(mod.get("mass_delta") or mod.get("delta_mass") or MASS[name]),
            }
        )
    return normalized


def chemistry(sequence: str, row: dict[str, str]) -> tuple[str, str]:
    if row.get("other_modifications"):
        mods = normalize_mods(sequence, json.loads(row["other_modifications"] or "[]"))
        oxidation = row.get("oxidation_sites") or ";".join(str(m["position"]) for m in mods if m.get("name") == "Oxidation")
        return json.dumps(mods, separators=(",", ":")), oxidation
    if row.get("modification_positions"):
        mods, oxidation = mods_from_mass_positions(sequence, row["modification_positions"])
        return json.dumps(mods, separators=(",", ":")), oxidation
    if row.get("modified_sequence"):
        mods, oxidation = mods_from_tokens(sequence, row["modified_sequence"])
        return json.dumps(mods, separators=(",", ":")), oxidation
    mods = oxidation_mods(sequence, row.get("oxidation_sites") or "")
    return json.dumps(mods, separators=(",", ":")), row.get("oxidation_sites") or ""


def minutes(row: dict[str, str]) -> str:
    if row.get("retention_time_min") not in {None, ""}:
        return str(row["retention_time_min"])
    if row.get("retention_time") not in {None, ""}:
        return str(row["retention_time"])
    if row.get("retention_time_seconds") not in {None, ""}:
        return str(float(row["retention_time_seconds"]) / 60.0)
    return ""


def engine_for(dataset: str) -> str:
    if dataset == "PXD031171":
        return "Comet-LDA"
    if dataset == "PXD023665":
        return "MaxQuant"
    return "MSFragger"


def truth_index(dataset: str) -> dict[tuple[str, ...], str]:
    path = require(TRUTH_TABLES[dataset], f"{dataset} truth table")
    by_scan: dict[tuple[str, ...], set[str]] = defaultdict(set)
    by_sequence: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for row in read_tsv(path):
        status = (
            row.get("validation_status")
            or row.get("cohort_status")
            or row.get("true_site_status")
            or "SOURCE_QUALIFIED"
        )
        if dataset == "PXD028601":
            if row.get("cohort_status") != "SOURCE_QUALIFIED" or row.get("native_mapping_status") != "VALIDATED":
                continue
            site = unique_site(row.get("independent_true_site_alternatives") if row.get("true_site_status") == "UNIQUE_TRUE_SITE" else "")
        else:
            if status and "HOLD" in status:
                continue
            site = unique_site(
                row.get("true_reference_sites")
                or row.get("phospho_sites")
                or row.get("true_phospho_sites")
                or row.get("ground_truth_site")
            )
        if not site:
            continue
        sequence = row.get("peptide_sequence") or row.get("sequence") or ""
        raw = raw_name(row["raw_file"]) if row.get("raw_file") else ""
        scan = str(row.get("scan_number") or row.get("native_scan") or "")
        charge = str(row.get("charge") or "")
        if raw and scan and charge:
            by_scan[(raw, scan, charge, sequence)].add(site)
        if raw and sequence:
            by_sequence[(raw, sequence)].add(site)
        if sequence:
            by_sequence[("", sequence)].add(site)
    index = {}
    for key, sites in by_scan.items():
        if len(sites) == 1:
            index[key] = next(iter(sites))
    for key, sites in by_sequence.items():
        if len(sites) == 1:
            index[("seq",) + key] = next(iter(sites))
    return index


def lookup_truth(index: dict[tuple[str, ...], str], row: dict[str, str]) -> str:
    raw = raw_name(row["raw_file"])
    scan = str(row.get("native_scan") or row.get("scan_number") or "")
    charge = str(row.get("charge") or "")
    sequence = row["peptide_sequence"]
    for key in (
        (raw, scan, charge, sequence),
        ("seq", raw, sequence),
        ("seq", "", sequence),
    ):
        if key in index:
            return index[key]
    return ""


def cohort_rows(dataset: str) -> list[dict[str, str]]:
    if dataset == "PXD000138":
        path = require(
            ROOT / "results/PXD000138/formal/unified_search/benchmark/main_localization_benchmark.tsv",
            "PXD000138 main localization benchmark",
        )
        return read_tsv(path)
    if dataset == "PXD031171":
        path = require(
            ROOT / "results/PXD031171/formal/benchmark/main_six_tool_benchmark.tsv",
            "PXD031171 main six-tool benchmark",
        )
        return read_tsv(path)
    path = require(ROOT / f"results/{dataset}/dl_benchmark_v1/benchmark_psm.tsv", f"{dataset} frozen cohort")
    return read_tsv(path)


def package_mods(dataset: str) -> dict[str, dict[str, str]]:
    package = "published_comet_lda" if dataset == "PXD031171" else "msfragger_primary"
    path = ROOT / f"results/{dataset}/benchmark_inputs/{package}/common/psm_manifest.tsv"
    if not path.is_file():
        return {}
    return {row.get("spectrum_id") or row.get("benchmark_psm_id"): row for row in read_tsv(path)}


def run_assets(dataset: str, run_ids: list[str]) -> list[dict[str, str]]:
    assets = []
    for run_id in run_ids:
        spectra = ROOT / f"results/{dataset}/formal/spectra/{run_id}"
        raw_path = ROOT / f"data/{dataset}/raw/{run_id}.raw"
        mgf = spectra / f"{run_id}.mgf"
        mzml = spectra / f"{run_id}.mzML"
        indexed = spectra / f"{run_id}.indexed.mzML"
        metadata = spectra / f"{run_id}-metadata.txt"
        assets.append(
            {
                "raw_file": f"{run_id}.raw",
                "run_id": run_id,
                "raw_path": str(raw_path),
                "raw_available": str(raw_path.is_file()),
                "mgf_path": str(mgf),
                "mgf_available": str(mgf.is_file()),
                "mzml_path": str(mzml),
                "mzml_available": str(mzml.is_file()),
                "indexed_mzml_path": str(indexed),
                "indexed_mzml_available": str(indexed.is_file()),
                "metadata_path": str(metadata),
                "metadata_available": str(metadata.is_file()),
                "fragmentation_method": "HCD",
                "acquisition_method": "",
                "normalized_collision_energy": "",
                "collision_energy_source": "",
            }
        )
        if not mgf.is_file():
            raise FileNotFoundError(f"Missing MGF for {dataset} {run_id}: {mgf}")
    return assets


def assemble_dataset(dataset: str) -> dict[str, object]:
    source_rows = cohort_rows(dataset)
    package = package_mods(dataset)
    truth_lookup = truth_index(dataset) if dataset in ADDITIONAL else {}
    runtime = []
    truths = []
    evaluation = []
    skipped = {"missing_truth": 0, "truth_not_candidate": 0, "not_single_phospho": 0}
    for source in source_rows:
        sequence = source.get("peptide_sequence") or source.get("sequence") or ""
        scan = str(source.get("native_scan") or source.get("scan_number") or "")
        charge = str(source.get("charge") or source.get("precursor_charge") or "")
        raw = raw_name(source.get("raw_file") or "")
        run_id = run_id_of({**source, "raw_file": raw})
        candidates = source.get("candidate_sites") or source.get("candidate_STY_sites") or ";".join(map(str, sty_sites(sequence)))
        candidate_list = [part for part in candidates.split(";") if part]
        if len(candidate_list) < 2:
            skipped["not_single_phospho"] += 1
            continue
        phospho_count = source.get("n_phospho") or source.get("phospho_count") or "1"
        if str(phospho_count) not in {"1", "1.0"}:
            skipped["not_single_phospho"] += 1
            continue
        if dataset in ADDITIONAL:
            truth = lookup_truth(truth_lookup, {**source, "raw_file": raw, "native_scan": scan, "charge": charge, "peptide_sequence": sequence})
            evidence = "SOURCE_QUALIFIED_MAPPING"
        else:
            truth = unique_site(source.get("ground_truth_site") or source.get("truth_sites"))
            evidence = source.get("truth_evidence") or source.get("truth_mapping_status") or "DESIGN_MAPPING"
        if not truth:
            skipped["missing_truth"] += 1
            continue
        if truth not in candidate_list:
            skipped["truth_not_candidate"] += 1
            continue
        packed = package.get(source.get("spectrum_id") or "")
        chemistry_row = dict(source)
        if packed and packed.get("other_modifications"):
            chemistry_row["other_modifications"] = packed["other_modifications"]
        other, oxidation = chemistry(sequence, chemistry_row)
        psm_id = source.get("psm_id") or source.get("benchmark_psm_id")
        spectrum_id = source.get("spectrum_id") or f"{dataset}:{raw}:scan={scan}"
        row = {
            "psm_id": psm_id,
            "search_psm_id": source.get("search_psm_id") or psm_id,
            "spectrum_id": spectrum_id,
            "raw_file": raw,
            "run_id": run_id,
            "native_scan": scan,
            "peptide_sequence": sequence,
            "charge": charge,
            "precursor_mz": source.get("precursor_mz") or source.get("precursor_mz_value") or "",
            "retention_time_min": minutes(source),
            "candidate_sites": ";".join(candidate_list),
            "candidate_count": str(len(candidate_list)),
            "oxidation_sites": oxidation,
            "benchmark_psm_id": source.get("benchmark_psm_id") or source.get("search_psm_id") or psm_id,
            "dataset": dataset,
            "n_phospho": "1",
            "candidate_site_count": str(len(candidate_list)),
            "candidate_combination_count": str(len(candidate_list)),
            "other_modifications": other,
            "fragmentation": source.get("fragmentation") or "HCD",
            "identification_engine": source.get("identification_engine") or engine_for(dataset),
            "identification_score": source.get("identification_score") or source.get("search_score") or "",
            "identification_pep": source.get("identification_pep") or source.get("pep") or "",
            "identification_qvalue": source.get("identification_qvalue") or source.get("psm_qvalue") or source.get("psm_q_value") or "",
            "identification_branch": source.get("identification_branch") or "",
            "identification_cohort": source.get("identification_cohort") or source.get("dataset_membership") or "manuscript_prepared",
            "source_psm_id": source.get("source_psm_id") or psm_id,
            "input_version": "manuscript_prepared_inputs",
            "split": source.get("split") or "",
            "synthetic_family_component": source.get("synthetic_family_component") or source.get("truth_construct_ids") or sequence,
        }
        runtime.append(row)
        truths.append(
            {
                "dataset": dataset,
                "psm_id": psm_id,
                "raw_file": raw,
                "native_scan": scan,
                "charge": charge,
                "peptide_sequence": sequence,
                "n_phospho": "1",
                "truth_validity": "VERIFIED",
                "truth_status": source.get("truth_status") or "VERIFIED",
                "true_phospho_sites": truth,
                "truth_evidence_level": evidence,
                "truth_source": evidence,
            }
        )
        evaluation.append(
            {
                "psm_id": psm_id,
                "raw_file": raw,
                "native_scan": scan,
                "scan_number": scan,
                "peptide_sequence": sequence,
                "sequence": sequence,
                "charge": charge,
                "truth_sites": truth,
                "ground_truth_site": truth,
            }
        )
    if not runtime:
        raise RuntimeError(f"{dataset}: no localization PSMs assembled from current preprocess products")
    dest = OUT / dataset
    candidates = []
    for row in runtime:
        for site in row["candidate_sites"].split(";"):
            candidates.append(
                {
                    "candidate_id": f"{row['psm_id']}|sites={site}",
                    "psm_id": row["psm_id"],
                    "spectrum_id": row["spectrum_id"],
                    "peptide_sequence": row["peptide_sequence"],
                    "charge": row["charge"],
                    "candidate_sites": site,
                    "n_phospho": "1",
                    "other_modifications": row["other_modifications"],
                }
            )
    write_tsv(dest / "benchmark_psm.tsv", runtime, RUNTIME_FIELDS)
    write_tsv(dest / "common/psm_manifest.tsv", runtime, RUNTIME_FIELDS)
    write_tsv(dest / "common/candidate_manifest.tsv", candidates, CANDIDATE_FIELDS)
    write_tsv(dest / "verified_truth.tsv", truths, TRUTH_FIELDS)
    write_tsv(dest / "evaluation_cohort.tsv", evaluation, EVAL_FIELDS)
    write_tsv(dest / "common/run_assets.tsv", run_assets(dataset, sorted({row["run_id"] for row in runtime})), ASSET_FIELDS)
    summary = {
        "dataset": dataset,
        "input_psms": len(runtime),
        "candidate_rows": len(candidates),
        "skipped": skipped,
        "output": str(dest),
        "truth_withheld_from_runtime_tables": True,
    }
    (dest / "freeze_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = [assemble_dataset(dataset) for dataset in DATASETS]
    (OUT / "assembly_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "datasets": [row["dataset"] for row in summaries]}, indent=2))


if __name__ == "__main__":
    main()
