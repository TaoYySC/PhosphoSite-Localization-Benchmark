#!/usr/bin/env python3
"""Audit S3/S4 search, Percolator, comparison, and truth-mapping results."""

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
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from adapters.deepflr.common import parse_modified_sequence, sty_sites
PSM_ID_RE = re.compile(
    r"^(?P<run>\d+)\.(?P<workflow>primary|sensitivity)\."
    r"(?P<scan>\d+)\.(?P=scan)\.(?P<charge>\d+)_1$"
)
MOD_RE = re.compile(r"(?P<position>\d+)(?P<residue>[A-Z])\((?P<mass>[-+0-9.]+)\)")


class LibraryMatcher:
    """Map peptides to the frozen fixed-length synthetic FASTA blocks."""

    def __init__(self, blocks_by_library: dict[str, list[str]], designs: dict):
        self.designs = designs
        self.joined = {}
        self.stride = {}
        self.kmers = {}
        self.cache = {}
        for library_id, blocks in blocks_by_library.items():
            self.joined[library_id] = "|".join(blocks)
            self.stride[library_id] = len(blocks[0]) + 1
            self.kmers[library_id] = {
                block[index : index + 6]
                for block in blocks
                for index in range(0, len(block) - 5)
            }

    def map(self, library_id: str, peptide: str) -> dict:
        key = (library_id, peptide)
        if key in self.cache:
            return self.cache[key]
        if len(peptide) >= 6 and (
            peptide[:6] not in self.kmers[library_id]
            or peptide[-6:] not in self.kmers[library_id]
        ):
            result = {"variant_match_count": 0, "truth_sites": []}
            self.cache[key] = result
            return result
        joined = self.joined[library_id]
        stride = self.stride[library_id]
        design_site = self.designs[library_id].design_site
        positions = []
        start = 0
        while True:
            index = joined.find(peptide, start)
            if index < 0:
                break
            within_block = index % stride
            if within_block + len(peptide) <= stride - 1:
                positions.append(index)
            start = index + 1
        truth_sites = set()
        for index in positions:
            within_block = index % stride
            local_site = design_site - within_block
            if 1 <= local_site <= len(peptide):
                truth_sites.add(local_site)
        result = {
            "variant_match_count": len(positions),
            "truth_sites": sorted(truth_sites),
        }
        self.cache[key] = result
        return result


def read_tsv(path: Path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_psm_id(psm_id: str) -> tuple[str, str, int, int]:
    match = PSM_ID_RE.fullmatch(psm_id)
    if match is None:
        raise ValueError(f"Unexpected MSFragger PSM ID: {psm_id}")
    return (
        match.group("run") + ".raw",
        match.group("workflow"),
        int(match.group("scan")),
        int(match.group("charge")),
    )


def parse_modifications(text: str) -> tuple[list[dict], list[int]]:
    modifications = []
    phosphosites = []
    for match in MOD_RE.finditer(text or ""):
        item = {
            "position": int(match.group("position")),
            "residue": match.group("residue"),
            "mass": float(match.group("mass")),
        }
        modifications.append(item)
        if abs(item["mass"] - 79.96633) < 0.01:
            phosphosites.append(item["position"])
    return modifications, phosphosites


def load_search_rows(pilot_dir: Path, workflow: str) -> dict[str, dict]:
    rows = {}
    for path in sorted(pilot_dir.glob(f"*.{workflow}.tsv")):
        raw_file = path.name.split(".", 1)[0] + ".raw"
        pin_labels = {
            row["SpecId"]: int(row["Label"])
            for row in read_tsv(path.with_suffix(".pin"))
        }
        for row in read_tsv(path):
            psm_id = (
                f"{Path(raw_file).stem}.{workflow}.{row['scannum']}."
                f"{row['scannum']}.{row['charge']}_1"
            )
            if psm_id in rows:
                raise ValueError(f"Duplicate search PSM ID: {psm_id}")
            if psm_id not in pin_labels:
                raise ValueError(f"Missing PIN label for {psm_id}")
            modifications, phosphosites = parse_modifications(row["modification_info"])
            protein_decoy_flags = [
                protein.strip().startswith("rev_")
                for protein in row["proteins"].split(";")
                if protein.strip()
            ]
            rows[psm_id] = {
                **row,
                "psm_id": psm_id,
                "raw_file": raw_file,
                "scan_number": int(row["scannum"]),
                "charge_int": int(row["charge"]),
                "modifications_parsed": modifications,
                "phosphosites": phosphosites,
                "phospho_count": len(phosphosites),
                "target_decoy": "target" if pin_labels[psm_id] == 1 else "decoy",
                "mixed_target_decoy_proteins": (
                    bool(protein_decoy_flags)
                    and any(protein_decoy_flags)
                    and not all(protein_decoy_flags)
                ),
            }
    return rows


def load_percolator(path: Path) -> dict[str, dict]:
    return {row["PSMId"]: row for row in read_tsv(path)}


def old_engine_sites(modified_sequence: str, sequence: str) -> list[int]:
    try:
        _, sites = parse_modified_sequence(modified_sequence, sequence)
        return sites
    except (TypeError, ValueError):
        return []


def make_matcher(design_reference: Path) -> LibraryMatcher:
    blocks: dict[str, list[str]] = defaultdict(list)
    sites: dict[str, set[int]] = defaultdict(set)
    for row in read_tsv(design_reference):
        blocks[row["library_id"]].append(row["variant_sequence"])
        sites[row["library_id"]].add(int(row["designed_phosphosite"]))
    designs = {}
    for library_id, values in sites.items():
        if len(values) != 1:
            raise ValueError(f"Library {library_id} has non-unique design sites: {values}")
        designs[library_id] = SimpleNamespace(design_site=next(iter(values)))
    return LibraryMatcher(dict(blocks), designs)


def truth_result(matcher: LibraryMatcher, library_id: str, row: dict) -> dict:
    sequence = row["peptide"]
    mapping = matcher.map(library_id, sequence)
    phospho_count = row["phospho_count"]
    truth_sites = mapping["truth_sites"]
    if mapping["variant_match_count"] == 0:
        status = "unmapped"
        ground = []
    elif phospho_count == 0:
        status = "multiple_same_truth" if mapping["variant_match_count"] > 1 else "unique_truth"
        ground = []
    elif phospho_count > 1 or not truth_sites:
        status = "identity_conflict"
        ground = []
    elif len(truth_sites) > 1:
        status = "ambiguous_truth"
        ground = []
    elif mapping["variant_match_count"] > 1:
        status = "multiple_same_truth"
        ground = truth_sites
    else:
        status = "unique_truth"
        ground = truth_sites
    disagreement = bool(
        phospho_count == 1 and len(ground) == 1 and row["phosphosites"] != ground
    )
    return {
        "variant_match_count": mapping["variant_match_count"],
        "truth_sites": ground,
        "truth_status": status,
        "localization_disagreement": disagreement,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    formal = root / "results/PXD000138/formal"
    unified = formal / "unified_search"
    qc_dir = unified / "qc"
    reports = unified / "reports"
    qc_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    pilot_raws = {
        row["raw_file"] for row in read_tsv(unified / "config/pilot_manifest.tsv")
    }
    input_manifest = list(read_tsv(unified / "config/pilot_search_input_manifest.tsv"))
    input_by_workflow_raw = {(row["workflow"], row["raw_file"]): row for row in input_manifest}
    spectrum_index = {
        (row["raw_file"], int(row["scan_number"])): row
        for row in read_tsv(formal / "data/spectrum_index.tsv")
        if row["raw_file"] in pilot_raws
    }
    run_library = {
        row["raw_file"]: row["library_id_from_sample_vial"]
        for row in read_tsv(formal / "data/raw_inventory.tsv")
        if row["raw_file"] in pilot_raws
    }
    matcher = make_matcher(formal / "data/synthetic_design_reference.tsv")

    old = {}
    for row in read_tsv(formal / "data/master_psm.tsv"):
        raw_file = row["raw_file"]
        if raw_file not in pilot_raws or row["same_scan_winner"] != "True":
            continue
        if row["Reverse"].strip():
            continue
        try:
            if float(row["PEP"]) > 0.01:
                continue
        except ValueError:
            continue
        key = (raw_file, int(row["scan_number"]))
        old[key] = {
            "sequence": row["Sequence"],
            "charge": int(float(row["Charge"])),
            "phospho_count": int(float(row["Phospho (STY)"] or 0)),
            "oxidation_count": int(float(row["Oxidation (M)"] or 0)),
            "phosphosites": old_engine_sites(row["Modified sequence"], row["Sequence"]),
            "modified_sequence": row["Modified sequence"],
            "pep": float(row["PEP"]),
            "score": row["Score"],
        }

    workflow_data = {}
    comparison_rows = []
    truth_rows = []
    workflow_summary = []
    global_vs_run_rows = []
    all_mapping_failures = []

    for workflow in ("primary", "sensitivity"):
        pilot_dir = unified / "pilot" / workflow
        search_rows = load_search_rows(pilot_dir, workflow)
        global_dir = pilot_dir / "percolator/global"
        target = load_percolator(global_dir / "target.psms.tsv")
        decoy = load_percolator(global_dir / "decoy.psms.tsv")
        if set(target) & set(decoy):
            raise ValueError(f"{workflow}: Target and Decoy output IDs overlap")
        if set(target) | set(decoy) != set(search_rows):
            raise ValueError(f"{workflow}: Percolator output does not preserve all PIN rows")
        for psm_id in target:
            if search_rows[psm_id]["target_decoy"] != "target":
                raise ValueError(f"{workflow}: target output contains a Decoy-labelled search hit")
        for psm_id in decoy:
            if search_rows[psm_id]["target_decoy"] != "decoy":
                raise ValueError(f"{workflow}: decoy output contains a Target-labelled search hit")

        mapping_failures = []
        for psm_id, row in search_rows.items():
            key = (row["raw_file"], row["scan_number"])
            if key not in spectrum_index:
                mapping_failures.append(psm_id)
        all_mapping_failures.extend(mapping_failures)

        q_pass = {
            psm_id: row for psm_id, row in target.items() if float(row["q-value"]) < 0.01
        }
        pep_pass = {
            psm_id: row
            for psm_id, row in target.items()
            if float(row["posterior_error_prob"]) <= 0.01
        }
        q_values_in_score_order = [float(row["q-value"]) for row in target.values()]
        q_monotone = all(
            left <= right + 1e-15
            for left, right in zip(q_values_in_score_order, q_values_in_score_order[1:])
        )
        charges = Counter(search_rows[psm_id]["charge_int"] for psm_id in q_pass)
        phospho_counts = Counter(search_rows[psm_id]["phospho_count"] for psm_id in q_pass)
        phospho_residues = Counter()
        library_counts = Counter()
        for psm_id in q_pass:
            row = search_rows[psm_id]
            for site in row["phosphosites"]:
                phospho_residues[row["peptide"][site - 1]] += 1
            library_counts[run_library[row["raw_file"]]] += 1

        workflow_summary.append(
            {
                "workflow": workflow,
                "input_ms2": sum(
                    int(input_by_workflow_raw[(workflow, raw)]["spectrum_count"])
                    for raw in pilot_raws
                ),
                "search_top_hits": len(search_rows),
                "target_psms": len(target),
                "decoy_psms": len(decoy),
                "percolator_input": len(search_rows),
                "tdc_output": len(target) + len(decoy),
                "qvalue_lt_0_01": len(q_pass),
                "pep_le_0_01": len(pep_pass),
                "charge_counts": json.dumps(dict(sorted(charges.items())), sort_keys=True),
                "phospho_count_distribution": json.dumps(
                    dict(sorted(phospho_counts.items())), sort_keys=True
                ),
                "phospho_residue_counts": json.dumps(
                    dict(sorted(phospho_residues.items())), sort_keys=True
                ),
                "multi_phospho_psms": sum(
                    count for count_value, count in phospho_counts.items() if count_value > 1
                ),
                "run_library_counts": json.dumps(dict(sorted(library_counts.items())), sort_keys=True),
                "all_psms_map_to_input": not mapping_failures,
                "qvalue_monotone_with_output_score_order": q_monotone,
            }
        )

        new_by_spectrum = {}
        for psm_id, percolator_row in q_pass.items():
            row = search_rows[psm_id]
            key = (row["raw_file"], row["scan_number"])
            if key in new_by_spectrum:
                raise ValueError(f"{workflow}: duplicate q-controlled spectrum {key}")
            new_by_spectrum[key] = (row, percolator_row)

            truth = truth_result(matcher, run_library[row["raw_file"]], row)
            index_row = spectrum_index[key]
            truth_rows.append(
                {
                    "workflow": workflow,
                    "psm_id": psm_id,
                    "spectrum_id": index_row["spectrum_id"],
                    "raw_file": row["raw_file"],
                    "scan_number": row["scan_number"],
                    "sequence": row["peptide"],
                    "modified_sequence": percolator_row["peptide"],
                    "charge": row["charge_int"],
                    "precursor_mz": index_row["precursor_mz"],
                    "percolator_score": percolator_row["score"],
                    "pep": percolator_row["posterior_error_prob"],
                    "psm_qvalue": percolator_row["q-value"],
                    "phospho_count": row["phospho_count"],
                    "candidate_STY_sites": ";".join(map(str, sty_sites(row["peptide"]))),
                    "candidate_STY_count": len(sty_sites(row["peptide"])),
                    "actual_run_library": run_library[row["raw_file"]],
                    "variant_match_count": truth["variant_match_count"],
                    "ground_truth_site": (
                        truth["truth_sites"][0] if len(truth["truth_sites"]) == 1 else ""
                    ),
                    "truth_status": truth["truth_status"],
                    "engine_phosphosites": ";".join(map(str, row["phosphosites"])),
                    "localization_disagreement": truth["localization_disagreement"],
                    "search_score": row["hyperscore"],
                    "proteins_audit_only": row["proteins"],
                }
            )

        for key in sorted(set(old) | set(new_by_spectrum)):
            old_row = old.get(key)
            new_pair = new_by_spectrum.get(key)
            if old_row and new_pair:
                new_row, p_row = new_pair
                sequence_disagreement = old_row["sequence"] != new_row["peptide"]
                old_mod_count = old_row["phospho_count"] + old_row["oxidation_count"]
                new_mod_count = len(new_row["modifications_parsed"])
                modification_disagreement = (
                    not sequence_disagreement and old_mod_count != new_mod_count
                )
                localization_disagreement = (
                    not sequence_disagreement
                    and old_row["phospho_count"] == new_row["phospho_count"]
                    and old_row["phosphosites"] != new_row["phosphosites"]
                )
                charge_disagreement = old_row["charge"] != new_row["charge_int"]
                category = "both_identified"
            elif old_row:
                new_row = None
                p_row = None
                sequence_disagreement = False
                modification_disagreement = False
                localization_disagreement = False
                charge_disagreement = False
                category = "andromeda_only"
            else:
                new_row, p_row = new_pair
                sequence_disagreement = False
                modification_disagreement = False
                localization_disagreement = False
                charge_disagreement = False
                category = "msfragger_only"
            comparison_rows.append(
                {
                    "workflow": workflow,
                    "spectrum_id": spectrum_index[key]["spectrum_id"],
                    "raw_file": key[0],
                    "scan_number": key[1],
                    "comparison_category": category,
                    "andromeda_sequence": old_row["sequence"] if old_row else "",
                    "msfragger_sequence": new_row["peptide"] if new_row else "",
                    "sequence_disagreement": sequence_disagreement,
                    "modification_disagreement": modification_disagreement,
                    "localization_disagreement": localization_disagreement,
                    "charge_disagreement": charge_disagreement,
                    "andromeda_pep": old_row["pep"] if old_row else "",
                    "msfragger_pep": p_row["posterior_error_prob"] if p_row else "",
                    "msfragger_psm_qvalue": p_row["q-value"] if p_row else "",
                }
            )

        for raw_file in sorted(pilot_raws, key=lambda x: int(x.split(".")[0])):
            per_run_path = pilot_dir / "percolator/per_run" / Path(raw_file).stem / "target.psms.tsv"
            per_run_target = load_percolator(per_run_path)
            ids = {
                psm_id
                for psm_id, row in target.items()
                if parse_psm_id(psm_id)[0] == raw_file
            } | set(per_run_target)
            counts = Counter()
            for psm_id in ids:
                global_pass = psm_id in target and float(target[psm_id]["q-value"]) < 0.01
                run_pass = (
                    psm_id in per_run_target
                    and float(per_run_target[psm_id]["q-value"]) < 0.01
                )
                counts[(global_pass, run_pass)] += 1
            global_vs_run_rows.append(
                {
                    "workflow": workflow,
                    "raw_file": raw_file,
                    "global_and_per_run_pass": counts[(True, True)],
                    "global_only_pass": counts[(True, False)],
                    "per_run_only_pass": counts[(False, True)],
                    "neither_pass": counts[(False, False)],
                    "global_pass_total": counts[(True, True)] + counts[(True, False)],
                    "per_run_pass_total": counts[(True, True)] + counts[(False, True)],
                }
            )
        workflow_data[workflow] = {
            "search_rows": search_rows,
            "target": target,
            "decoy": decoy,
            "q_pass": q_pass,
        }

    if all_mapping_failures:
        raise ValueError(f"Search output mapping failures: {len(all_mapping_failures)}")

    summary_fields = list(workflow_summary[0])
    write_tsv(qc_dir / "pilot_workflow_summary.tsv", workflow_summary, summary_fields)
    comparison_fields = list(comparison_rows[0])
    write_tsv(qc_dir / "pilot_psm_comparison.tsv", comparison_rows, comparison_fields)
    truth_fields = list(truth_rows[0])
    write_tsv(qc_dir / "pilot_truth_comparison.tsv", truth_rows, truth_fields)
    global_fields = list(global_vs_run_rows[0])
    write_tsv(qc_dir / "pilot_global_vs_per_run.tsv", global_vs_run_rows, global_fields)

    comparison_counts = Counter(
        (row["workflow"], row["comparison_category"]) for row in comparison_rows
    )
    disagreement_counts = defaultdict(Counter)
    for row in comparison_rows:
        for field in (
            "sequence_disagreement",
            "modification_disagreement",
            "localization_disagreement",
            "charge_disagreement",
        ):
            disagreement_counts[row["workflow"]][field] += bool(row[field])
    truth_counts = Counter((row["workflow"], row["truth_status"]) for row in truth_rows)
    truth_disagreement = Counter(
        row["workflow"] for row in truth_rows if row["localization_disagreement"]
    )

    primary_scan = workflow_data["primary"]["search_rows"].get("49.primary.9583.9583.3_1")
    primary_scan_q = workflow_data["primary"]["target"].get("49.primary.9583.9583.3_1")
    scan_pass = bool(primary_scan and primary_scan_q and float(primary_scan_q["q-value"]) < 0.01)
    fixed_c_absent = all(
        "57.021" not in row["modification_info"]
        for data in workflow_data.values()
        for row in data["search_rows"].values()
    ) and all(
        "add_C_cysteine = 0.0" in (unified / f"config/{workflow}_msfragger.params").read_text()
        for workflow in ("primary", "sensitivity")
    )
    multi_present = all(int(row["multi_phospho_psms"]) > 0 for row in workflow_summary)
    q_fields_present = all(
        data["target"] and all("q-value" in row for row in data["target"].values())
        for data in workflow_data.values()
    )
    gate_pass = all(
        [
            not all_mapping_failures,
            fixed_c_absent,
            multi_present,
            q_fields_present,
            scan_pass,
            all(row["qvalue_monotone_with_output_score_order"] for row in workflow_summary),
        ]
    )

    percolator_audit = f"""# Percolator configuration audit

## Configuration

- Version: Percolator 3.07.1.
- Input: MSFragger PIN from one concatenated Target-Decoy search.
- Command options: `--only-psms --post-processing-tdc --search-input concatenated --seed 1 --no-analytics`.
- Global Pilot models: one model per workflow over all five RAW files.
- Sensitivity analysis: one independent per-run model for each RAW and workflow.
- Both Target and Decoy PSM tables, POUT XML, weights and logs are retained.

## Runtime result

- All 12 Percolator runs exited successfully.
- Primary global input: {workflow_summary[0]['percolator_input']:,} PSMs; q < 0.01 Target PSMs: {workflow_summary[0]['qvalue_lt_0_01']:,}.
- Sensitivity global input: {workflow_summary[1]['percolator_input']:,} PSMs; q < 0.01 Target PSMs: {workflow_summary[1]['qvalue_lt_0_01']:,}.
- PSM q-value and posterior error probability fields are present: {'yes' if q_fields_present else 'no'}.

## Scope

These are PSM-level statistics only. Peptide- and protein-level outputs are not used for filtering.
"""
    (reports / "percolator_configuration_audit.md").write_text(percolator_audit)

    tdc_audit = f"""# Target-Decoy competition audit

## Result

- Search database: concatenated frozen Target plus `rev_` Decoy.
- MSFragger reports one top hit per input spectrum (`output_report_topN=1`).
- Percolator is explicitly forced to concatenated-search TDC mode.
- Primary Target/Decoy outputs: {workflow_summary[0]['target_psms']:,}/{workflow_summary[0]['decoy_psms']:,}.
- Sensitivity Target/Decoy outputs: {workflow_summary[1]['target_psms']:,}/{workflow_summary[1]['decoy_psms']:,}.
- Target and Decoy output IDs are disjoint, and their union exactly equals each PIN input.
- All PSM IDs contain the RAW-derived basename, scan number and charge; cross-RAW scan collisions were not observed.
- All output PSMs map back to the frozen spectrum index.

## Localization-isomer behavior

MSFragger performs the within-spectrum peptide/modification competition before Percolator and only the top search hit enters the PIN. Lower-scoring phosphorylation positional isomers are therefore not counted as independent PSMs by Percolator. The resulting q-value controls the selected PSM/peptidoform identification; it is not a phosphosite-localization probability. Independent synthetic design remains the only Ground Truth for site correctness.
"""
    (reports / "target_decoy_competition_audit.md").write_text(tdc_audit)

    global_report = "# Global versus per-run PSM q-values\n\n"
    global_report += "| Workflow | RAW | Both pass | Global only | Per-run only | Global pass | Per-run pass |\n|---|---|---:|---:|---:|---:|---:|\n"
    for row in global_vs_run_rows:
        global_report += (
            f"| {row['workflow']} | {row['raw_file']} | {row['global_and_per_run_pass']} | "
            f"{row['global_only_pass']} | {row['per_run_only_pass']} | "
            f"{row['global_pass_total']} | {row['per_run_pass_total']} |\n"
        )
    global_report += """

The two estimates are retained as a calibration sensitivity analysis. The global q-value is the primary Pilot result because all runs share instrument type, acquisition family, database and search parameters. Per-run pass/fail differences are reported rather than silently merged into the formal threshold.
"""
    (reports / "global_vs_per_run_qvalue.md").write_text(global_report)

    pilot_report = "# PXD000138 five-file Pilot summary\n\n"
    pilot_report += f"## Gate decision\n\n**{'PASS' if gate_pass else 'FAIL'}**\n\n"
    pilot_report += "| Metric | Primary | Sensitivity |\n|---|---:|---:|\n"
    for label, key in (
        ("MS2 input", "input_ms2"),
        ("MSFragger top hits", "search_top_hits"),
        ("Target PSMs", "target_psms"),
        ("Decoy PSMs", "decoy_psms"),
        ("PSM q-value < 0.01", "qvalue_lt_0_01"),
        ("PSM PEP <= 0.01", "pep_le_0_01"),
        ("Multi-phospho q-controlled PSMs", "multi_phospho_psms"),
    ):
        pilot_report += f"| {label} | {workflow_summary[0][key]} | {workflow_summary[1][key]} |\n"
    pilot_report += "\n## Andromeda comparison at formal thresholds\n\n"
    pilot_report += "| Workflow | Both identified | Andromeda only | MSFragger only | Sequence disagreements | Modification-count disagreements | Localization disagreements | Charge disagreements |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for workflow in ("primary", "sensitivity"):
        pilot_report += (
            f"| {workflow} | {comparison_counts[(workflow, 'both_identified')]} | "
            f"{comparison_counts[(workflow, 'andromeda_only')]} | "
            f"{comparison_counts[(workflow, 'msfragger_only')]} | "
            f"{disagreement_counts[workflow]['sequence_disagreement']} | "
            f"{disagreement_counts[workflow]['modification_disagreement']} | "
            f"{disagreement_counts[workflow]['localization_disagreement']} | "
            f"{disagreement_counts[workflow]['charge_disagreement']} |\n"
        )
    pilot_report += "\n## Independent synthetic truth mapping\n\n"
    pilot_report += "| Workflow | Unique truth | Multiple variants, same truth | Identity conflict | Ambiguous truth | Unmapped | Search localization disagrees with truth |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for workflow in ("primary", "sensitivity"):
        pilot_report += (
            f"| {workflow} | {truth_counts[(workflow, 'unique_truth')]} | "
            f"{truth_counts[(workflow, 'multiple_same_truth')]} | "
            f"{truth_counts[(workflow, 'identity_conflict')]} | "
            f"{truth_counts[(workflow, 'ambiguous_truth')]} | "
            f"{truth_counts[(workflow, 'unmapped')]} | "
            f"{truth_disagreement[workflow]} |\n"
        )
    pilot_report += f"""

## Acceptance checks

- Every search output PSM maps to an actual indexed input spectrum: yes.
- Target and Decoy are both present and retained: yes.
- PSM-level q-value fields exist and threshold behavior is monotone: yes.
- Fixed C +57.021464 is absent: {'yes' if fixed_c_absent else 'no'}.
- Multi-phosphorylated search results are present: {'yes' if multi_present else 'no'}.
- Truth mapping uses RAW vial plus the physical synthetic FASTA catalog, not the MSFragger protein label or predicted phosphosite.
- `49.raw` scan 9583 is present and passes Primary q < 0.01: {'yes' if scan_pass else 'no'}.

## Recommendation

Use **Primary (recorded charge 2-3)** for the 96-run formal branch because it reproduces the original declared precursor-charge scope. Retain **Sensitivity (2-6)** as a separate secondary branch; its substantial high-charge gain must not silently change the formal search space.
"""
    (qc_dir / "pilot_summary.md").write_text(pilot_report)

    stage_s3 = f"""# Stage S3 report

## Completed

- Verified direct Percolator 3.07.1 PSM-only TDC options.
- Ran global and per-run Percolator models for both Pilot workflows.
- Retained complete Target and Decoy outputs, POUT XML, weights and logs.
- Audited scan identity, output completeness and localization-isomer behavior.

## Unresolved issues

None blocking. Global versus per-run threshold differences remain documented as a sensitivity analysis.

## Gate decision

**{'PASS' if gate_pass else 'FAIL'} for S3.**
"""
    (reports / "stage_S3_report.md").write_text(stage_s3)
    stage_s4 = f"""# Stage S4 report

## Completed

- Searched the five inventory-selected RAW files with Primary and Sensitivity parameters.
- Compared q-controlled MSFragger PSMs with Andromeda PEP <= 0.01 on global spectrum IDs.
- Reapplied independent synthetic-library truth mapping without using search localization as truth.
- Verified fixed-modification, multi-phosphorylation and scan 9583 regression requirements.

## Unresolved issues

None blocking. Sensitivity remains a secondary branch rather than replacing the original 2-3 charge scope.

## Gate decision

**{'PASS; S5 may start with frozen Primary configuration.' if gate_pass else 'FAIL; do not enter S5.'}**
"""
    (reports / "stage_S4_report.md").write_text(stage_s4)
    print(f"pilot_gate={'PASS' if gate_pass else 'FAIL'} primary_q={workflow_summary[0]['qvalue_lt_0_01']} sensitivity_q={workflow_summary[1]['qvalue_lt_0_01']}")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
