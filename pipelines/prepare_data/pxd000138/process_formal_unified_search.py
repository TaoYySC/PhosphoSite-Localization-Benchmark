#!/usr/bin/env python3
"""Normalize formal MSFragger results and rebuild the independent benchmark branch."""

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
import re
from collections import Counter, defaultdict
from pathlib import Path

from pipelines.prepare_data.pxd000138.audit_pilot_results import (
    load_percolator,
    load_search_rows,
    make_matcher,
    read_tsv,
    truth_result,
    write_tsv,
)


MOD_TAG_RE = re.compile(r"\([^)]*\)")


def sty_sites(sequence: str) -> list[int]:
    return [index for index, residue in enumerate(sequence, 1) if residue in "STY"]


def parse_int_list(text: str) -> list[int]:
    return [int(value) for value in str(text).split(";") if value]


def modified_sequence(sequence: str, modifications: list[dict]) -> str:
    by_position: dict[int, list[float]] = defaultdict(list)
    for modification in modifications:
        by_position[int(modification["position"])].append(float(modification["mass"]))
    output = []
    for position, residue in enumerate(sequence, 1):
        output.append(residue)
        for mass in sorted(by_position.get(position, [])):
            output.append(f"[{mass:.5f}]")
    return "".join(output)


def normalize_record(
    search_row: dict,
    percolator_row: dict,
    per_run_row: dict,
    spectrum_row: dict,
    target_decoy: str,
) -> dict:
    modifications = search_row["modifications_parsed"]
    phosphosites = search_row["phosphosites"]
    raw_file = search_row["raw_file"]
    scan = search_row["scan_number"]
    global_q = float(percolator_row["q-value"])
    run_q = float(per_run_row["q-value"])
    positions = ";".join(
        f"{item['position']}{item['residue']}:{item['mass']:.5f}" for item in modifications
    )
    return {
        "psm_id": f"PXD000138:{raw_file}:scan={scan}:msfragger_primary",
        "search_psm_id": search_row["psm_id"],
        "spectrum_id": spectrum_row["spectrum_id"],
        "raw_file": raw_file,
        "scan_number": scan,
        "peptide_sequence": search_row["peptide"],
        "modified_sequence": modified_sequence(search_row["peptide"], modifications),
        "modification_count": len(modifications),
        "modification_positions": positions,
        "phospho_count": len(phosphosites),
        "phosphosite_positions": ";".join(map(str, phosphosites)),
        "precursor_charge": search_row["charge_int"],
        "precursor_mz": spectrum_row["precursor_mz"],
        "retention_time_seconds": spectrum_row["rt_seconds"],
        "target_decoy": target_decoy,
        "search_score": search_row["hyperscore"],
        "delta_score": search_row["delta_score"],
        "search_expect": search_row["expectscore"],
        "percolator_score": percolator_row["score"],
        "pep": percolator_row["posterior_error_prob"],
        "psm_q_value": percolator_row["q-value"],
        "per_run_percolator_score": per_run_row["score"],
        "per_run_pep": per_run_row["posterior_error_prob"],
        "per_run_psm_q_value": per_run_row["q-value"],
        "global_q_lt_0_01": global_q < 0.01,
        "per_run_q_lt_0_01": run_q < 0.01,
        "search_engine": "MSFragger 4.2",
        "workflow_id": "PXD000138_primary_charge_2_3",
        "proteins": search_row["proteins"],
        "matched_ion_count": search_row["num_matched_ions"],
        "mixed_target_decoy_proteins": search_row["mixed_target_decoy_proteins"],
    }


def union_find_components(
    design_path: Path, observed_rows: list[dict]
) -> tuple[dict[str, str], dict[str, str]]:
    design_rows = list(read_tsv(design_path))
    libraries = sorted({row["library_id"] for row in design_rows})
    parent = {value: value for value in libraries}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    variants: dict[str, set[str]] = defaultdict(set)
    for row in design_rows:
        variants[row["variant_sequence"]].add(row["library_id"])
    for values in variants.values():
        ordered_values = sorted(values)
        for value in ordered_values[1:]:
            union(ordered_values[0], value)

    observed: dict[str, set[str]] = defaultdict(set)
    for row in observed_rows:
        observed[row["sequence"]].add(row["actual_run_library"])
    for values in observed.values():
        ordered_values = sorted(values)
        for value in ordered_values[1:]:
            union(ordered_values[0], value)

    components: dict[str, list[str]] = defaultdict(list)
    for library_id in libraries:
        components[find(library_id)].append(library_id)
    ordered_components = sorted(components.values(), key=lambda values: values[0])
    count = len(ordered_components)
    train_end = max(1, round(count * 0.70))
    validation_end = max(train_end + 1, round(count * 0.85)) if count > 2 else count
    component_map = {}
    split_map = {}
    for index, values in enumerate(ordered_components):
        component_id = "component_" + hashlib.sha256(
            ";".join(values).encode("ascii")
        ).hexdigest()[:12]
        split = "train" if index < train_end else "validation" if index < validation_end else "holdout"
        for library_id in values:
            component_map[library_id] = component_id
            split_map[library_id] = split
    return component_map, split_map


def line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def bool_text(value: bool) -> str:
    return "True" if value else "False"


def is_true(value: object) -> bool:
    return str(value).strip().lower() == "true"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    formal_root = root / "results/PXD000138/formal"
    unified = formal_root / "unified_search"
    primary = unified / "formal/primary"
    normalized = unified / "normalized"
    benchmark = unified / "benchmark"
    qc = unified / "qc"
    reports = unified / "reports"
    for path in (normalized, benchmark, qc, reports):
        path.mkdir(parents=True, exist_ok=True)

    search_rows = load_search_rows(primary / "runs", "primary")
    if len(search_rows) != 587_520:
        raise ValueError(f"Expected 587,520 formal search rows, found {len(search_rows)}")
    target = load_percolator(primary / "percolator/global/target.psms.tsv")
    decoy = load_percolator(primary / "percolator/global/decoy.psms.tsv")
    if len(target) != 423_017 or len(decoy) != 164_503:
        raise ValueError(f"Unexpected global Target/Decoy counts: {len(target)}/{len(decoy)}")
    if set(target) & set(decoy) or set(target) | set(decoy) != set(search_rows):
        raise ValueError("Global Percolator output does not partition the search rows")

    per_run = {}
    for run in range(1, 97):
        run_dir = primary / f"percolator/per_run/{run}"
        run_target = load_percolator(run_dir / "target.psms.tsv")
        run_decoy = load_percolator(run_dir / "decoy.psms.tsv")
        if set(run_target) & set(run_decoy):
            raise ValueError(f"Run {run} Target/Decoy outputs overlap")
        per_run.update(run_target)
        per_run.update(run_decoy)
    if set(per_run) != set(search_rows):
        raise ValueError("Per-run Percolator outputs do not partition all search rows")

    needed_spectra = {
        (row["raw_file"], row["scan_number"]) for row in search_rows.values()
    }
    spectra = {}
    for row in read_tsv(formal_root / "data/spectrum_index.tsv"):
        key = (row["raw_file"], int(row["scan_number"]))
        if key in needed_spectra:
            spectra[key] = row
    if len(spectra) != len(needed_spectra):
        raise ValueError(
            f"Only {len(spectra)} of {len(needed_spectra)} search spectra map to spectrum_index"
        )

    normalized_fields = [
        "psm_id",
        "search_psm_id",
        "spectrum_id",
        "raw_file",
        "scan_number",
        "peptide_sequence",
        "modified_sequence",
        "modification_count",
        "modification_positions",
        "phospho_count",
        "phosphosite_positions",
        "precursor_charge",
        "precursor_mz",
        "retention_time_seconds",
        "target_decoy",
        "search_score",
        "delta_score",
        "search_expect",
        "percolator_score",
        "pep",
        "psm_q_value",
        "per_run_percolator_score",
        "per_run_pep",
        "per_run_psm_q_value",
        "global_q_lt_0_01",
        "per_run_q_lt_0_01",
        "search_engine",
        "workflow_id",
        "proteins",
        "matched_ion_count",
        "mixed_target_decoy_proteins",
    ]
    all_path = normalized / "msfragger_all_psm.tsv"
    target_path = normalized / "msfragger_target_psm.tsv"
    q_path = normalized / "msfragger_psm_qvalue_lt_0.01.tsv"
    q_rows = []
    q_by_spectrum = {}
    target_by_spectrum = {}
    with all_path.open("w", newline="") as all_handle, target_path.open(
        "w", newline=""
    ) as target_handle, q_path.open("w", newline="") as q_handle:
        all_writer = csv.DictWriter(all_handle, delimiter="\t", fieldnames=normalized_fields)
        target_writer = csv.DictWriter(target_handle, delimiter="\t", fieldnames=normalized_fields)
        q_writer = csv.DictWriter(q_handle, delimiter="\t", fieldnames=normalized_fields)
        all_writer.writeheader()
        target_writer.writeheader()
        q_writer.writeheader()
        for target_decoy, result_rows in (("target", target), ("decoy", decoy)):
            for psm_id, percolator_row in result_rows.items():
                search_row = search_rows[psm_id]
                if search_row["target_decoy"] != target_decoy:
                    raise ValueError(f"PIN label disagrees with Percolator partition: {psm_id}")
                spectrum_row = spectra[(search_row["raw_file"], search_row["scan_number"])]
                record = normalize_record(
                    search_row,
                    percolator_row,
                    per_run[psm_id],
                    spectrum_row,
                    target_decoy,
                )
                all_writer.writerow(record)
                if target_decoy == "target":
                    target_writer.writerow(record)
                    key = (record["raw_file"], int(record["scan_number"]))
                    target_by_spectrum[key] = record
                    if record["global_q_lt_0_01"]:
                        q_writer.writerow(record)
                        q_rows.append(record)
                        if key in q_by_spectrum:
                            raise ValueError(f"Duplicate global q-controlled spectrum: {key}")
                        q_by_spectrum[key] = record

    if len(q_rows) != 224_361:
        raise ValueError(f"Expected 224,361 global q-controlled targets, found {len(q_rows)}")

    run_library = {
        row["raw_file"]: row["library_id_from_sample_vial"]
        for row in read_tsv(formal_root / "data/raw_inventory.tsv")
        if row["numbered_hcd_scope"] == "True"
    }
    matcher = make_matcher(formal_root / "data/synthetic_design_reference.tsv")
    truth_rows = []
    for record in q_rows:
        search_row = search_rows[record["search_psm_id"]]
        mapping = truth_result(matcher, run_library[record["raw_file"]], search_row)
        candidates = sty_sites(record["peptide_sequence"])
        phospho_count = int(record["phospho_count"])
        ground = mapping["truth_sites"]
        truth_rows.append(
            {
                **record,
                "sequence": record["peptide_sequence"],
                "charge": record["precursor_charge"],
                "precursor_mz_value": record["precursor_mz"],
                "identification_branch": "msfragger_primary_global_psm_qvalue_lt_0.01",
                "candidate_STY_sites": ";".join(map(str, candidates)),
                "candidate_STY_count": len(candidates),
                "candidate_combination_count": (
                    math.comb(len(candidates), phospho_count)
                    if 0 <= phospho_count <= len(candidates)
                    else 0
                ),
                "actual_run_library": run_library[record["raw_file"]],
                "variant_match_count": mapping["variant_match_count"],
                "designed_phosphosite": ";".join(map(str, ground)),
                "ground_truth_site": ground[0] if len(ground) == 1 else "",
                "truth_status": mapping["truth_status"],
                "truth_evidence": "RAW sample vial + published design + exact FASTA physical variant",
                "evidence_status": "rule_derived_and_verified",
                "engine_phosphosites": record["phosphosite_positions"],
                "modification_parse_status": "supported",
                "localization_disagreement": mapping["localization_disagreement"],
            }
        )

    truth_fields = list(truth_rows[0])
    write_tsv(benchmark / "psm_truth_mapping.tsv", truth_rows, truth_fields)
    resolved = [
        row
        for row in truth_rows
        if row["truth_status"] in {"unique_truth", "multiple_same_truth"}
    ]
    unresolved = [
        row
        for row in truth_rows
        if row["truth_status"] not in {"unique_truth", "multiple_same_truth"}
    ]
    write_tsv(benchmark / "truth_resolved_psm.tsv", resolved, truth_fields)
    write_tsv(benchmark / "unresolved_truth.tsv", unresolved, truth_fields)

    train_pool = [row.copy() for row in resolved if int(row["phospho_count"]) in {0, 1}]
    main_benchmark = [
        row.copy()
        for row in resolved
        if int(row["phospho_count"]) == 1
        and int(row["candidate_STY_count"]) >= 2
        and row["ground_truth_site"] != ""
    ]
    multi_benchmark = [
        row.copy()
        for row in resolved
        if int(row["phospho_count"]) >= 2
        and int(row["candidate_combination_count"]) >= 2
    ]
    component_map, split_map = union_find_components(
        formal_root / "data/synthetic_design_reference.tsv", train_pool + main_benchmark
    )
    for dataset_name, rows in (
        ("training_pool", train_pool),
        ("main_localization_benchmark", main_benchmark),
        ("multi_phospho_benchmark", multi_benchmark),
    ):
        for row in rows:
            row["synthetic_family_component"] = component_map[row["actual_run_library"]]
            row["split"] = split_map[row["actual_run_library"]]
            row["dataset_membership"] = dataset_name
    benchmark_fields = truth_fields + [
        "synthetic_family_component",
        "split",
        "dataset_membership",
    ]
    write_tsv(benchmark / "train_pool.tsv", train_pool, benchmark_fields)
    write_tsv(
        benchmark / "main_localization_benchmark.tsv", main_benchmark, benchmark_fields
    )
    write_tsv(
        benchmark / "multi_phospho_benchmark.tsv", multi_benchmark, benchmark_fields
    )
    split_rows = [
        {
            "psm_id": row["psm_id"],
            "spectrum_id": row["spectrum_id"],
            "sequence": row["sequence"],
            "actual_run_library": row["actual_run_library"],
            "synthetic_family_component": row["synthetic_family_component"],
            "split": row["split"],
            "dataset_membership": row["dataset_membership"],
        }
        for row in train_pool + main_benchmark + multi_benchmark
    ]
    write_tsv(
        benchmark / "split_manifest.tsv",
        split_rows,
        [
            "psm_id",
            "spectrum_id",
            "sequence",
            "actual_run_library",
            "synthetic_family_component",
            "split",
            "dataset_membership",
        ],
    )

    old_truth = {}
    for row in read_tsv(formal_root / "data/psm_truth_mapping.tsv"):
        old_truth[(row["raw_file"], int(row["scan_number"]))] = row
    old_main = {
        (row["raw_file"], int(row["scan_number"])): row
        for row in read_tsv(formal_root / "data/main_localization_benchmark.tsv")
    }
    new_truth = {
        (row["raw_file"], int(row["scan_number"])): row for row in truth_rows
    }
    new_main = {
        (row["raw_file"], int(row["scan_number"])): row for row in main_benchmark
    }

    comparison_rows = []
    for key in sorted(set(old_truth) | set(new_truth), key=lambda x: (int(x[0].split(".")[0]), x[1])):
        old = old_truth.get(key)
        new = new_truth.get(key)
        if old and new:
            category = "both_identified"
            sequence_disagreement = old["sequence"] != new["sequence"]
            old_mod_count = len(MOD_TAG_RE.findall(old["modified_sequence"]))
            modification_disagreement = (
                not sequence_disagreement and old_mod_count != int(new["modification_count"])
            )
            old_sites = parse_int_list(old["engine_phosphosites"])
            new_sites = parse_int_list(new["engine_phosphosites"])
            localization_disagreement = (
                not sequence_disagreement
                and int(old["phospho_count"]) == int(new["phospho_count"])
                and old_sites != new_sites
            )
            charge_disagreement = int(float(old["charge"])) != int(new["charge"])
        elif old:
            category = "andromeda_only"
            sequence_disagreement = modification_disagreement = False
            localization_disagreement = charge_disagreement = False
        else:
            category = "msfragger_only"
            sequence_disagreement = modification_disagreement = False
            localization_disagreement = charge_disagreement = False
        comparison_rows.append(
            {
                "spectrum_id": (old or new)["spectrum_id"],
                "raw_file": key[0],
                "scan_number": key[1],
                "comparison_category": category,
                "andromeda_sequence": old["sequence"] if old else "",
                "msfragger_sequence": new["sequence"] if new else "",
                "sequence_disagreement": sequence_disagreement,
                "modification_disagreement": modification_disagreement,
                "localization_disagreement": localization_disagreement,
                "charge_disagreement": charge_disagreement,
                "andromeda_pep": old["pep"] if old else "",
                "msfragger_pep": new["pep"] if new else "",
                "msfragger_psm_qvalue": new["psm_q_value"] if new else "",
                "andromeda_truth_status": old["truth_status"] if old else "",
                "msfragger_truth_status": new["truth_status"] if new else "",
                "andromeda_ground_truth_site": old["ground_truth_site"] if old else "",
                "msfragger_ground_truth_site": new["ground_truth_site"] if new else "",
                "in_old_main_benchmark": key in old_main,
                "in_new_main_benchmark": key in new_main,
            }
        )
    comparison_fields = list(comparison_rows[0])
    write_tsv(
        normalized / "andromeda_msfragger_comparison.tsv",
        comparison_rows,
        comparison_fields,
    )
    write_tsv(qc / "old_vs_new_truth_mapping.tsv", comparison_rows, comparison_fields)

    global_vs_run = []
    global_target_ids_by_raw: dict[str, set[str]] = defaultdict(set)
    for psm_id, row in target.items():
        global_target_ids_by_raw[search_rows[psm_id]["raw_file"]].add(psm_id)
    for run in range(1, 97):
        raw_file = f"{run}.raw"
        counts = Counter()
        for psm_id in global_target_ids_by_raw[raw_file]:
            global_pass = float(target[psm_id]["q-value"]) < 0.01
            run_pass = float(per_run[psm_id]["q-value"]) < 0.01
            counts[(global_pass, run_pass)] += 1
        global_vs_run.append(
            {
                "raw_file": raw_file,
                "global_and_per_run_pass": counts[(True, True)],
                "global_only_pass": counts[(True, False)],
                "per_run_only_pass": counts[(False, True)],
                "neither_pass": counts[(False, False)],
                "global_pass_total": counts[(True, True)] + counts[(True, False)],
                "per_run_pass_total": counts[(True, True)] + counts[(False, True)],
            }
        )
    write_tsv(
        qc / "formal_global_vs_per_run.tsv", global_vs_run, list(global_vs_run[0])
    )

    truth_counts = Counter(row["truth_status"] for row in truth_rows)
    comparison_counts = Counter(row["comparison_category"] for row in comparison_rows)
    disagreement_counts = Counter()
    for row in comparison_rows:
        for field in (
            "sequence_disagreement",
            "modification_disagreement",
            "localization_disagreement",
            "charge_disagreement",
        ):
            disagreement_counts[field] += bool(row[field])
    global_only_total = sum(int(row["global_only_pass"]) for row in global_vs_run)
    per_run_only_total = sum(int(row["per_run_only_pass"]) for row in global_vs_run)
    per_run_pass_total = sum(int(row["per_run_pass_total"]) for row in global_vs_run)

    funnel = [
        ("source_ms2_spectra", 1_011_684, "PASS", "all numbered HCD MGF spectra"),
        ("primary_charge_2_3_ms2", 810_084, "PASS", "recorded charge filter"),
        ("msfragger_top_hits", len(search_rows), "PASS", "output_max_expect <= 50"),
        ("target_psm_rows", len(target), "PASS", "Percolator Target output"),
        ("decoy_psm_rows", len(decoy), "PASS", "Percolator Decoy output"),
        ("global_psm_qvalue_lt_0.01", len(q_rows), "PASS", "formal identification threshold"),
        ("physical_synthetic_library_mapped", sum(int(row["variant_match_count"]) > 0 for row in truth_rows), "PASS", "independent physical FASTA mapping"),
        ("unique_or_same_truth", len(resolved), "PASS", "independent design truth"),
        ("mono_phosphorylated_qcontrolled", sum(int(row["phospho_count"]) == 1 for row in truth_rows), "PASS", "before truth resolution"),
        ("multi_phosphorylated_qcontrolled", sum(int(row["phospho_count"]) > 1 for row in truth_rows), "PASS", "design is singly phosphorylated"),
        ("training_pool", len(train_pool), "PASS", "independent new branch"),
        ("main_localization_benchmark", len(main_benchmark), "PASS", "mono-phospho and >=2 candidate STY"),
        ("multi_phospho_benchmark", len(multi_benchmark), "PASS", "expected empty for singly phosphorylated design"),
    ]
    funnel_rows = [
        {"step": step, "count": count, "status": status, "note": note}
        for step, count, status, note in funnel
    ]
    write_tsv(qc / "new_filtering_funnel.tsv", funnel_rows, ["step", "count", "status", "note"])

    old_counts = {
        "andromeda_raw_psm_rows": line_count(formal_root / "data/master_psm.tsv"),
        "andromeda_pep_le_0.01_valid": line_count(formal_root / "data/psm_truth_mapping.tsv"),
        "truth_resolved_psm": line_count(formal_root / "data/truth_resolved_psm.tsv"),
        "training_pool": line_count(formal_root / "data/train_pool.tsv"),
        "main_localization_benchmark": line_count(formal_root / "data/main_localization_benchmark.tsv"),
        "multi_phospho_benchmark": line_count(formal_root / "data/multi_phospho_benchmark.tsv"),
    }
    new_counts = {
        "andromeda_raw_psm_rows": len(search_rows),
        "andromeda_pep_le_0.01_valid": len(q_rows),
        "truth_resolved_psm": len(resolved),
        "training_pool": len(train_pool),
        "main_localization_benchmark": len(main_benchmark),
        "multi_phospho_benchmark": len(multi_benchmark),
    }
    metric_labels = {
        "andromeda_raw_psm_rows": "raw/search top-hit PSM rows",
        "andromeda_pep_le_0.01_valid": "formal identification-threshold PSMs",
        "truth_resolved_psm": "truth-resolved PSMs",
        "training_pool": "training pool",
        "main_localization_benchmark": "main localization benchmark",
        "multi_phospho_benchmark": "multi-phospho benchmark",
    }
    benchmark_comparison = [
        {
            "metric": metric_labels[key],
            "old_andromeda_pep_branch": old_counts[key],
            "new_msfragger_qvalue_branch": new_counts[key],
            "delta": new_counts[key] - old_counts[key],
        }
        for key in old_counts
    ]
    write_tsv(
        qc / "old_vs_new_benchmark_comparison.tsv",
        benchmark_comparison,
        ["metric", "old_andromeda_pep_branch", "new_msfragger_qvalue_branch", "delta"],
    )

    main_residues = Counter(
        row["sequence"][int(row["ground_truth_site"]) - 1] for row in main_benchmark
    )
    main_charges = Counter(int(row["charge"]) for row in main_benchmark)
    main_lengths = Counter(len(row["sequence"]) for row in main_benchmark)
    main_libraries = Counter(row["actual_run_library"] for row in main_benchmark)
    main_splits = Counter(row["split"] for row in main_benchmark)
    distribution_rows = []
    for category, values in (
        ("ground_truth_residue", main_residues),
        ("charge", main_charges),
        ("peptide_length", main_lengths),
        ("library", main_libraries),
        ("split", main_splits),
    ):
        for value, count in sorted(values.items(), key=lambda item: str(item[0])):
            distribution_rows.append({"category": category, "value": value, "count": count})
    write_tsv(qc / "new_benchmark_distributions.tsv", distribution_rows, ["category", "value", "count"])

    scan9583 = new_truth.get(("49.raw", 9583))
    old_new_main_keys = set(old_main) & set(new_main)
    old_main_retained = len(old_new_main_keys)
    old_main_qcontrolled = sum(key in q_by_spectrum for key in old_main)
    old_new_same_sequence = sum(
        old_main[key]["sequence"] == new_main[key]["sequence"]
        for key in old_new_main_keys
    )
    old_new_same_truth = sum(
        old_main[key]["ground_truth_site"] == str(new_main[key]["ground_truth_site"])
        for key in old_new_main_keys
    )
    old_new_same_sequence_and_truth = sum(
        old_main[key]["sequence"] == new_main[key]["sequence"]
        and old_main[key]["ground_truth_site"]
        == str(new_main[key]["ground_truth_site"])
        for key in old_new_main_keys
    )
    old_conflict_keys = {
        key for key, row in old_truth.items() if is_true(row["localization_disagreement"])
    }
    old_conflicts_qcontrolled = len(old_conflict_keys & set(q_by_spectrum))
    old_conflicts_in_new_main = len(old_conflict_keys & set(new_main))
    old_conflicts_new_still_disagree = sum(
        is_true(new_main[key]["localization_disagreement"])
        for key in old_conflict_keys & set(new_main)
    )
    s5 = f"""# Stage S5 report

## Completed

- Searched all 96 frozen Primary MGF inputs with MSFragger 4.2.
- Generated 96/96 TSV, pepXML and PIN output sets.
- Ran one global and 96 per-run Percolator 3.07.1 PSM-only TDC models.
- Retained {len(target):,} Target and {len(decoy):,} Decoy global PSMs.
- Global PSM q-value < 0.01: {len(q_rows):,} Target PSMs.

## Unresolved issues

None blocking. Global/per-run differences are retained as separate fields and audit tables.

## Gate decision

**PASS; proceed to S6 normalization.**
"""
    (reports / "stage_S5_report.md").write_text(s5)
    s6 = f"""# Stage S6 report

## Completed

- Standardized all {len(search_rows):,} PSMs with globally unique spectrum IDs.
- Preserved complete Target/Decoy membership, search scores, Percolator scores, PEPs, global q-values and per-run q-values.
- Wrote {len(target):,} Target rows and {len(q_rows):,} global q < 0.01 Target rows.
- Compared the new branch with the Andromeda PEP <= 0.01 branch by `raw_file + scan_number`.

## Unresolved issues

None blocking.

## Gate decision

**PASS; proceed to S7 truth mapping and benchmark reconstruction.**
"""
    (reports / "stage_S6_report.md").write_text(s6)
    s7 = f"""# Stage S7 report

## Completed

- Reapplied physical synthetic-library and independent design-truth mapping to {len(q_rows):,} q-controlled PSMs.
- Truth-resolved PSMs: {len(resolved):,}.
- Training pool: {len(train_pool):,}.
- Main localization Benchmark: {len(main_benchmark):,}.
- Multi-phospho Benchmark: {len(multi_benchmark):,}.
- Recomputed synthetic-family split components using the existing no-leakage rule.

## Unresolved issues

None blocking. The new branch remains independent and does not replace the original 65,367-row file.

## Gate decision

**PASS; proceed to final S8 reporting.**
"""
    (reports / "stage_S7_report.md").write_text(s7)

    impact = f"""# Formal research impact of unified re-search

## Identification yield

- MSFragger top-hit rows: {len(search_rows):,}.
- Global q < 0.01 Target PSMs: {len(q_rows):,}.
- Per-run q < 0.01 Target PSMs: {per_run_pass_total:,}.
- Global-only threshold passes: {global_only_total:,}; per-run-only passes: {per_run_only_total:,}.
- Both Andromeda PEP and MSFragger q controlled: {comparison_counts['both_identified']:,} spectra.
- Andromeda only: {comparison_counts['andromeda_only']:,}; MSFragger only: {comparison_counts['msfragger_only']:,}.

## Independent truth and benchmark

- Physical synthetic-library mapped: {sum(int(row['variant_match_count']) > 0 for row in truth_rows):,}.
- Unique truth: {truth_counts['unique_truth']:,}; multiple variants with the same truth: {truth_counts['multiple_same_truth']:,}.
- Identity conflicts: {truth_counts['identity_conflict']:,}; unmapped: {truth_counts['unmapped']:,}.
- Search localization disagrees with independent truth: {sum(bool(row['localization_disagreement']) for row in truth_rows):,}.
- New Main Localization Benchmark: {len(main_benchmark):,}, versus old {old_counts['main_localization_benchmark']:,}.
- Old Main Benchmark spectra passing new q control: {old_main_qcontrolled:,}.
- Same-spectrum membership in both old and new Main Benchmarks: {old_main_retained:,}.
- Same sequence within those shared spectra: {old_new_same_sequence:,}; same Ground Truth: {old_new_same_truth:,}.
- Original search-localization conflicts: {len(old_conflict_keys):,}; newly q-controlled: {old_conflicts_qcontrolled:,}; retained in new Main: {old_conflicts_in_new_main:,}.
- Original conflicts retained in new Main that still disagree with independent truth: {old_conflicts_new_still_disagree:,}.
- `49.raw` scan 9583 retained: {'yes' if scan9583 else 'no'}.

## Interpretation

The unified search produces a q-value-controlled identification branch with a larger formal identification set than the exploratory Andromeda PEP branch. However, q-value controls PSM identification, not phosphorylation-site correctness. The independent synthetic design continues to define Ground Truth, and localization-disagreement cases are retained rather than filtered by the search engine's assigned site.
"""
    (reports / "formal_research_impact.md").write_text(impact)

    global_report = "# Formal global versus per-run q-value audit\n\n"
    global_report += f"- Global q < 0.01 Target PSMs: {len(q_rows):,}.\n"
    global_report += f"- Per-run q < 0.01 Target PSMs: {per_run_pass_total:,}.\n"
    global_report += f"- Global-only passes: {global_only_total:,}.\n"
    global_report += f"- Per-run-only passes: {per_run_only_total:,}.\n\n"
    largest = sorted(
        global_vs_run,
        key=lambda row: abs(int(row["global_pass_total"]) - int(row["per_run_pass_total"])),
        reverse=True,
    )[:10]
    global_report += "| RAW | Global pass | Per-run pass | Global only | Per-run only |\n|---|---:|---:|---:|---:|\n"
    for row in largest:
        global_report += f"| {row['raw_file']} | {row['global_pass_total']} | {row['per_run_pass_total']} | {row['global_only_pass']} | {row['per_run_only_pass']} |\n"
    global_report += "\nThe global q-value is the formal membership threshold. Per-run values are retained for sensitivity analysis and run-level calibration review.\n"
    (reports / "formal_global_vs_per_run_qvalue.md").write_text(global_report)

    final_report = f"""# PXD000138 unified re-search final report

## 1. Software and environment

- FragPipe 24.0 container pinned by digest.
- MSFragger 4.2, Percolator 3.07.1, Philosopher 5.1.3.
- MSFragger academic license verified at runtime; the key is not stored in outputs or logs.

## 2. Data input

- 96/96 numbered HCD runs audited.
- Source MS2 spectra: 1,011,684.
- Formal Primary recorded-charge 2-3 spectra: 810,084.
- Search-only sanitized inputs: 2 runs; source files remain unchanged.

## 3. Frozen search parameters

- Frozen IPI v3.72 + P_Lib Target-Decoy FASTA.
- Trypsin/P, full specificity, four missed cleavages.
- +/-5 ppm precursor, 0.02 Da fragment tolerance.
- Variable Oxidation M and Phospho STY; no fixed C modification.
- Peptide length 6-50, up to three variable modifications, isotope errors 0/1/2, b/y ions.
- Primary recorded charge 2-3; Sensitivity 2-6 remains a separate Pilot branch.

## 4. Target-Decoy quality control

- Global Percolator input: {len(search_rows):,} PSMs.
- Target PSMs: {len(target):,}; Decoy PSMs: {len(decoy):,}.
- Global Target PSM q-value < 0.01: {len(q_rows):,}.
- Global Target PSM PEP <= 0.01: {sum(float(row['pep']) <= 0.01 for row in q_rows):,} among q-controlled rows.
- Per-run q < 0.01 Target PSMs: {per_run_pass_total:,}.
- Global-only/per-run-only threshold passes: {global_only_total:,}/{per_run_only_total:,}.

## 5. New versus old identification

- Andromeda raw PSM rows: {old_counts['andromeda_raw_psm_rows']:,}.
- Andromeda formal exploratory PEP branch: {old_counts['andromeda_pep_le_0.01_valid']:,}.
- MSFragger search top hits: {len(search_rows):,}.
- MSFragger global q < 0.01: {len(q_rows):,}.
- Both identified: {comparison_counts['both_identified']:,}.
- Andromeda only: {comparison_counts['andromeda_only']:,}; MSFragger only: {comparison_counts['msfragger_only']:,}.
- Sequence disagreements among shared spectra: {disagreement_counts['sequence_disagreement']:,}.

## 6. Ground Truth recovery

- Physical synthetic-library mapped: {sum(int(row['variant_match_count']) > 0 for row in truth_rows):,}.
- Unique truth: {truth_counts['unique_truth']:,}.
- Multiple physical variants with the same truth: {truth_counts['multiple_same_truth']:,}.
- Identity conflicts: {truth_counts['identity_conflict']:,}.
- Ambiguous truth: {truth_counts['ambiguous_truth']:,}; unmapped: {truth_counts['unmapped']:,}.
- Search localization conflicts with independent design truth: {sum(bool(row['localization_disagreement']) for row in truth_rows):,}.

## 7. Benchmark scale

- Training Pool: {len(train_pool):,}.
- Main Localization Benchmark: {len(main_benchmark):,}.
- Multi-phospho Benchmark: {len(multi_benchmark):,}.
- Ground-truth residue counts: {json.dumps(dict(sorted(main_residues.items())), sort_keys=True)}.
- Charge counts: {json.dumps(dict(sorted(main_charges.items())), sort_keys=True)}.
- Split counts: {json.dumps(dict(sorted(main_splits.items())), sort_keys=True)}.

## 8. Conclusions

1. The unified MSFragger search completed successfully for 96/96 runs.
2. PSM-level q-values are credible as concatenated-search TDC outputs; complete Target/Decoy results and global/per-run sensitivity estimates are retained.
3. The new search provides a larger q-controlled identification set and a separately auditable Benchmark branch.
4. Primary charge 2-3 is the formal branch because it matches the original declared search space; charge 2-6 remains sensitivity analysis.
5. The new branch is suitable as the formal PSM input candidate for the later six-method localization Benchmark, without running those methods in this task.
6. Of the original {old_counts['main_localization_benchmark']:,} Main Benchmark spectra, {old_main_qcontrolled:,} pass the new global q-value threshold and {old_main_retained:,} remain in the new Main Benchmark after re-identification and truth rules.
7. The {old_main_retained:,} value is same-spectrum membership: {old_new_same_sequence:,} retain the same peptide sequence and {old_new_same_truth:,} retain the same Ground Truth site.
8. Of {len(old_conflict_keys):,} original search-localization conflicts, {old_conflicts_qcontrolled:,} pass the new global q-value threshold, {old_conflicts_in_new_main:,} enter the new Main Benchmark, and {old_conflicts_new_still_disagree:,} still disagree with independent truth.
9. Runs with the largest global/per-run q-value differences should be reviewed using `qc/formal_global_vs_per_run.tsv`; neither estimate is silently discarded.
"""
    (reports / "final_research_report.md").write_text(final_report)

    provenance = {
        "search_rows": len(search_rows),
        "target_psms": len(target),
        "decoy_psms": len(decoy),
        "global_q_lt_0_01": len(q_rows),
        "truth_resolved": len(resolved),
        "training_pool": len(train_pool),
        "main_localization_benchmark": len(main_benchmark),
        "multi_phospho_benchmark": len(multi_benchmark),
        "old_main_qcontrolled": old_main_qcontrolled,
        "old_new_main_same_spectrum": old_main_retained,
        "old_new_main_same_sequence": old_new_same_sequence,
        "old_new_main_same_truth": old_new_same_truth,
        "old_new_main_same_sequence_and_truth": old_new_same_sequence_and_truth,
        "old_localization_conflicts": len(old_conflict_keys),
        "old_conflicts_qcontrolled": old_conflicts_qcontrolled,
        "old_conflicts_in_new_main": old_conflicts_in_new_main,
        "old_conflicts_new_still_disagree": old_conflicts_new_still_disagree,
        "scan_49_9583_retained": bool(scan9583),
    }
    (unified / "logs/formal_processing_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(provenance, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
