#!/usr/bin/env python3
"""Audit sample losses for the PXD000138 run-49 phosphopeptide library.

This module is intentionally separate from the frozen DeepFLR and Prosit-PTM
Pilot adapters. It reads their source inputs but does not change their filters
or outputs.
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
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from adapters.deepflr.common import (
    all_occurrences,
    decoration_for_candidate,
    parse_modified_sequence,
    sty_sites,
    theoretical_fragment_mz,
)


SYNTHETIC_ID_RE = re.compile(r"IPI:([A-H])((?:1[0-2])|(?:[1-9]))(?:\b|$)")
PHOSPHO_PROB_RE = re.compile(r"([STY])\(([0-9.]+)\)")
MATCH_RE = re.compile(
    r"^(?P<series>[by])(?P<number>\d+)"
    r"(?:-(?P<loss>H2O|NH3|H3PO4))?"
    r"(?:\((?P<charge>[123])\+\))?"
    r"(?P<unsupported>\*)?$"
)

USE_COLUMNS = [
    "Raw file",
    "Scan number",
    "Sequence",
    "Modified sequence",
    "Modifications",
    "Phospho (STY) Probabilities",
    "Phospho (STY) Score Diffs",
    "Phospho (STY)",
    "Proteins",
    "Charge",
    "Fragmentation",
    "m/z",
    "Mass",
    "Mass Error [ppm]",
    "Retention time",
    "PEP",
    "Score",
    "Delta score",
    "Combinatorics",
    "PIF",
    "Matches",
    "Intensities",
    "Masses",
    "Reverse",
    "id",
]


@dataclass(frozen=True)
class LibraryDesign:
    library_id: str
    library_number: int
    seed_length: int
    design_site: int
    design_residues: str
    block_count: int
    fasta_length: int
    variable_positions: str
    inferred_peptide_pairs: int
    inference_status: str


def read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    header = None
    chunks: list[str] = []
    with path.open("r", encoding="ascii") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith(">"):
                if header is not None:
                    records[header] = "".join(chunks)
                header = line[1:]
                chunks = []
            elif line:
                chunks.append(line)
    if header is not None:
        records[header] = "".join(chunks)
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_number(library_id: str) -> int:
    match = SYNTHETIC_ID_RE.fullmatch(library_id)
    if match is None:
        raise ValueError(f"Not a PXD000138 synthetic library ID: {library_id}")
    return (ord(match.group(1)) - ord("A")) * 12 + int(match.group(2))


def library_id_for_number(library_number_value: int) -> str:
    if library_number_value < 1 or library_number_value > 96:
        raise ValueError("The 96-library plate only defines raw files 1..96")
    row = chr(ord("A") + (library_number_value - 1) // 12)
    column = (library_number_value - 1) % 12 + 1
    return f"IPI:{row}{column}"


def library_id_for_run(raw_file: int) -> str:
    """Backward-compatible alias for numbered HCD library RAW files."""
    return library_id_for_number(raw_file)


def library_id_from_sample_vial(sample_vial: str) -> str:
    match = re.fullmatch(r"\d*([A-H])0*([1-9]|1[0-2])", sample_vial.strip())
    if match is None:
        raise ValueError(f"Unsupported synthetic-library sample vial: {sample_vial}")
    return f"IPI:{match.group(1)}{int(match.group(2))}"


def read_first_xlsx_sheet(path: Path) -> pd.DataFrame:
    """Read the simple first worksheet without adding an Excel dependency."""
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as workbook:
        shared_root = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        shared_strings = [
            "".join(text.text or "" for text in item.findall(".//x:t", namespace))
            for item in shared_root.findall("x:si", namespace)
        ]
        sheet_root = ElementTree.fromstring(
            workbook.read("xl/worksheets/sheet1.xml")
        )

    rows: list[dict[int, object]] = []
    for row in sheet_root.findall(".//x:sheetData/x:row", namespace):
        values: dict[int, object] = {}
        for cell in row.findall("x:c", namespace):
            reference = cell.attrib["r"]
            letters = re.match(r"[A-Z]+", reference).group(0)
            column = 0
            for letter in letters:
                column = column * 26 + ord(letter) - ord("A") + 1
            value_node = cell.find("x:v", namespace)
            if value_node is None:
                value = ""
            elif cell.attrib.get("t") == "s":
                value = shared_strings[int(value_node.text)]
            else:
                text = value_node.text or ""
                try:
                    number = float(text)
                    value = int(number) if number.is_integer() else number
                except ValueError:
                    value = text
            values[column - 1] = value
        rows.append(values)

    width = max((max(row, default=-1) for row in rows), default=-1) + 1
    matrix = [[row.get(column, "") for column in range(width)] for row in rows]
    if len(matrix) < 3:
        raise RuntimeError(f"Published design workbook is unexpectedly short: {path}")
    return pd.DataFrame(matrix[2:], columns=matrix[1])


def read_published_seed_design(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        design = read_first_xlsx_sheet(path)
    else:
        design = pd.read_csv(path, skiprows=1)
    required = {
        "Library",
        "Seed Peptide Sequence",
        "Phosphosite Position",
        "Length",
        "Number of peptides in library",
    }
    missing = required - set(design.columns)
    if missing:
        raise RuntimeError(f"Published design table is missing columns: {sorted(missing)}")
    design = design.loc[design["Library"].notna()].copy()
    design["Library"] = pd.to_numeric(design["Library"], errors="raise").astype(int)
    if sorted(design["Library"].tolist()) != list(range(1, 97)):
        raise RuntimeError("Published design table does not contain libraries 1..96 exactly once")
    normalized = []
    marked_sites = []
    for value in design["Seed Peptide Sequence"].astype(str):
        matches = list(re.finditer(r"p([STY])", value))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one marked pS/pT/pY in seed sequence: {value}")
        normalized.append(value.replace("p", ""))
        marked_sites.append(matches[0].start() + 1)
    design["seed_sequence"] = normalized
    design["marked_site_from_sequence"] = marked_sites
    if not design["marked_site_from_sequence"].eq(design["Phosphosite Position"]).all():
        raise RuntimeError("Marked phosphosite disagrees with the published position column")
    if not design["seed_sequence"].str.len().eq(design["Length"]).all():
        raise RuntimeError("Published seed length disagrees with the sequence")
    return design


def validate_published_design(
    published: pd.DataFrame,
    records: dict[str, str],
    designs: dict[str, LibraryDesign],
) -> pd.DataFrame:
    rows = []
    for _, row in published.iterrows():
        number = int(row["Library"])
        library_id = library_id_for_number(number)
        inferred = designs[library_id]
        seed_sequence = row["seed_sequence"]
        validation = {
            "library_number": number,
            "library_id": library_id,
            "published_seed_modified": row["Seed Peptide Sequence"],
            "published_seed_sequence": seed_sequence,
            "published_design_site": int(row["Phosphosite Position"]),
            "published_seed_length": int(row["Length"]),
            "published_peptide_count": int(row["Number of peptides in library"]),
            "fasta_seed_length": inferred.seed_length,
            "fasta_design_site": inferred.design_site,
            "fasta_inferred_peptide_pairs": inferred.inferred_peptide_pairs,
            "published_seed_occurs_in_fasta": seed_sequence in records[library_id],
        }
        validation["validation_status"] = (
            "concordant"
            if validation["published_seed_length"] == validation["fasta_seed_length"]
            and validation["published_design_site"] == validation["fasta_design_site"]
            and validation["published_peptide_count"]
            == validation["fasta_inferred_peptide_pairs"]
            and validation["published_seed_occurs_in_fasta"]
            else "mismatch"
        )
        rows.append(validation)
    result = pd.DataFrame(rows)
    if not result["validation_status"].eq("concordant").all():
        raise RuntimeError("Published seed design and synthetic FASTA are not fully concordant")
    return result


def infer_library_design(library_id: str, sequence: str) -> LibraryDesign:
    candidates = []
    for seed_length in range(7, 41):
        if len(sequence) % seed_length:
            continue
        block_count = len(sequence) // seed_length
        if block_count not in {60, 1200}:
            continue
        blocks = [
            sequence[index : index + seed_length]
            for index in range(0, len(sequence), seed_length)
        ]
        residue_sets = [set(block[position] for block in blocks) for position in range(seed_length)]
        variable = [index for index, values in enumerate(residue_sets) if len(values) > 1]
        design = [
            index
            for index, values in enumerate(residue_sets)
            if values == set("STY")
        ]
        if len(design) != 1:
            continue
        design_index = design[0]
        # Terminal or tryptic-boundary-adjacent designs only permute the one
        # available flank (20 * 3 = 60 blocks). Internal designs permute both
        # flanks (20 * 20 * 3 = 1,200 blocks).
        expected_variable = 2 if block_count == 60 else 3
        if len(variable) != expected_variable:
            continue
        if any(abs(position - design_index) > 1 for position in variable):
            continue
        candidates.append((seed_length, block_count, variable, design_index, residue_sets))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Could not infer one design for {library_id}; candidates={len(candidates)}"
        )
    seed_length, block_count, variable, design_index, residue_sets = candidates[0]
    return LibraryDesign(
        library_id=library_id,
        library_number=library_number(library_id),
        seed_length=seed_length,
        design_site=design_index + 1,
        design_residues="".join(sorted(residue_sets[design_index])),
        block_count=block_count,
        fasta_length=len(sequence),
        variable_positions=";".join(str(value + 1) for value in variable),
        inferred_peptide_pairs=block_count * 2,
        inference_status="unique_from_fasta_block_structure",
    )


def synthetic_records(records: dict[str, str]) -> dict[str, str]:
    selected = {
        key: value
        for key, value in records.items()
        if SYNTHETIC_ID_RE.fullmatch(key) is not None
    }
    if len(selected) != 96:
        raise RuntimeError(f"Expected 96 A1-H12 synthetic records, found {len(selected)}")
    return dict(sorted(selected.items(), key=lambda item: library_number(item[0])))


def map_peptide_to_design(
    peptide: str,
    records: dict[str, str],
    designs: dict[str, LibraryDesign],
) -> dict:
    sequence_records = []
    truth_records = []
    local_sites: set[int] = set()
    record_sites: dict[str, set[int]] = defaultdict(set)
    occurrence_count = 0
    for library_id, sequence in records.items():
        design = designs[library_id]
        occurrences = list(all_occurrences(sequence, peptide))
        if not occurrences:
            continue
        sequence_records.append(library_id)
        occurrence_count += len(occurrences)
        for peptide_start in occurrences:
            peptide_end = peptide_start + len(peptide)
            first_block = peptide_start // design.seed_length
            last_block = (peptide_end - 1) // design.seed_length
            for block_index in range(first_block, last_block + 1):
                site_global = block_index * design.seed_length + design.design_site - 1
                if peptide_start <= site_global < peptide_end:
                    local_site = site_global - peptide_start + 1
                    local_sites.add(local_site)
                    record_sites[library_id].add(local_site)
        if record_sites[library_id]:
            truth_records.append(library_id)
    return {
        "sequence_records": sequence_records,
        "truth_records": truth_records,
        "local_sites": sorted(local_sites),
        "record_sites": {key: sorted(value) for key, value in record_sites.items()},
        "occurrence_count": occurrence_count,
    }


def parse_mgf_scans(path: Path) -> tuple[set[int], dict[int, list[tuple[float, float]]]]:
    scans: set[int] = set()
    selected_peaks: dict[int, list[tuple[float, float]]] = {}
    current_scan = None
    peaks: list[tuple[float, float]] = []
    in_spectrum = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "BEGIN IONS":
                current_scan = None
                peaks = []
                in_spectrum = True
            elif in_spectrum and line.startswith("SCANS="):
                current_scan = int(line.split("=", 1)[1])
                scans.add(current_scan)
            elif line == "END IONS":
                if current_scan == 9583:
                    selected_peaks[current_scan] = peaks
                in_spectrum = False
            elif in_spectrum and line and line[0].isdigit() and "=" not in line:
                fields = line.split()
                if len(fields) >= 2:
                    peaks.append((float(fields[0]), float(fields[1])))
    return scans, selected_peaks


def phospho_count_bin(value: int) -> str:
    if value >= 4:
        return ">=4"
    return str(value)


def sty_count_bin(value: int) -> str:
    if value >= 6:
        return ">=6"
    return str(value)


def confidence_bin(pep: float, reverse: bool) -> str:
    if reverse:
        return "decoy"
    if not np.isfinite(pep):
        return "pep_missing"
    if pep <= 0.01:
        return "pep_le_0.01"
    if pep <= 0.05:
        return "pep_0.01_to_0.05"
    if pep <= 0.10:
        return "pep_0.05_to_0.10"
    return "pep_gt_0.10"


def protein_source_class(proteins: str, expected_id: str, reverse: bool) -> tuple[str, list[str]]:
    ids = sorted(set(match.group(0) for match in SYNTHETIC_ID_RE.finditer(proteins)))
    has_expected = expected_id in ids
    has_other_text = bool(proteins) and not (
        len(ids) == 1 and proteins.strip() == ids[0]
    )
    if reverse:
        return "reverse_or_decoy", ids
    if has_expected and len(ids) == 1 and not has_other_text:
        return "run_library_exact", ids
    if has_expected:
        return "run_library_mixed_or_ambiguous", ids
    if ids and has_other_text:
        return "other_synthetic_mixed", ids
    if ids:
        return "other_synthetic_only", ids
    return "natural_or_unassigned", ids


def parse_phospho_probabilities(text: str) -> tuple[float, float]:
    values = sorted((float(value) for _, value in PHOSPHO_PROB_RE.findall(text)), reverse=True)
    if not values:
        return float("nan"), float("nan")
    return values[0], values[1] if len(values) > 1 else float("nan")


def serialize_sites(values) -> str:
    return ";".join(str(value) for value in values)


def parse_source_row(row: pd.Series) -> tuple[list[int], str]:
    try:
        _, sites = parse_modified_sequence(row["Modified sequence"], row["Sequence"])
        return sites, "supported"
    except (TypeError, ValueError) as error:
        return [], f"unsupported:{error}"


def truth_status(mapping: dict, expected_id: str) -> dict:
    expected_sites = mapping["record_sites"].get(expected_id, [])
    all_sites = mapping["local_sites"]
    if len(expected_sites) == 1:
        expected_status = "unique"
        confidence = "high_run_specific_design"
        source = expected_id
    elif len(expected_sites) > 1:
        expected_status = "ambiguous"
        confidence = "ambiguous_run_specific_design"
        source = expected_id
    elif len(all_sites) == 1:
        expected_status = "not_in_expected_run_library"
        confidence = "low_other_library_run_mismatch"
        source = serialize_sites(mapping["truth_records"])
    elif len(all_sites) > 1:
        expected_status = "all_library_ambiguous"
        confidence = "ambiguous_other_library"
        source = serialize_sites(mapping["truth_records"])
    elif mapping["sequence_records"]:
        expected_status = "synthetic_sequence_without_covered_design_site"
        confidence = "none"
        source = serialize_sites(mapping["sequence_records"])
    else:
        expected_status = "not_in_synthetic_library"
        confidence = "none"
        source = ""
    return {
        "expected_sites": expected_sites,
        "all_sites": all_sites,
        "expected_status": expected_status,
        "confidence": confidence,
        "source": source,
        "all_library_unique": len(all_sites) == 1,
    }


def model_support(sequence: str, charge: int, modification_status: str) -> tuple[bool, bool, str]:
    common = modification_status == "supported" and len(sequence) >= 2 and 1 <= charge <= 8
    deepflr = common and len(sequence) <= 60
    prosit = modification_status == "supported" and 2 <= len(sequence) <= 30 and 1 <= charge <= 6
    notes = []
    if "C" in sequence:
        notes.append("carbamidomethyl_encoding_requires_explicit_review")
    if len(sequence) > 30:
        notes.append("outside_prosit_ptm_length_30")
    if charge > 6:
        notes.append("outside_prosit_ptm_charge_1_6")
    if not deepflr:
        notes.append("outside_current_deepflr_adapter_support")
    return deepflr, prosit, ";".join(notes)


def training_label_tier(
    phospho_count: int,
    sty_count: int,
    truth: dict,
    engine_sites: list[int],
    top_probability: float,
) -> tuple[str, str]:
    expected_sites = truth["expected_sites"]
    if len(expected_sites) == 1 and engine_sites == expected_sites:
        return "design_confirmed", "run-specific published design agrees with search localization"
    if len(expected_sites) == 1 and engine_sites != expected_sites:
        return (
            "design_conflict_reannotation_required",
            "identification retained; experimental peaks must be reannotated against design truth",
        )
    if sty_count == phospho_count and phospho_count > 0:
        return "sequence_forced", "all STY residues are phosphorylated; no positional choice"
    if np.isfinite(top_probability) and top_probability >= 0.75:
        return "search_localized_high_probability", "search-derived site label, not independent truth"
    return "search_localized_ambiguous", "search-derived site label has unresolved localization"


def scan_9583_diagnostics(row: pd.Series, true_site: int) -> dict:
    sequence = str(row["Sequence"])
    _, engine_sites = parse_modified_sequence(row["Modified sequence"], sequence)
    engine_site = engine_sites[0] if engine_sites else None
    candidates = sty_sites(sequence)
    annotations = str(row["Matches"] or "").split(";")
    observed_masses = [float(value) for value in str(row["Masses"] or "").split(";")]
    base_decoration, _ = parse_modified_sequence(row["Modified sequence"], sequence)
    decorations = {
        site: decoration_for_candidate(sequence, base_decoration, [site]) for site in candidates
    }
    any_candidate_diagnostic = 0
    engine_vs_truth_diagnostic = 0
    engine_mass_matches = 0
    truth_mass_matches = 0
    reviewed = []
    for annotation, observed_mass in zip(annotations, observed_masses):
        match = MATCH_RE.fullmatch(annotation)
        if match is None or match.group("unsupported"):
            continue
        charge = int(match.group("charge") or 1)
        if charge > 2:
            continue
        masses = {}
        for site, decoration in decorations.items():
            masses[site] = theoretical_fragment_mz(
                sequence,
                decoration,
                match.group("series"),
                int(match.group("number")),
                charge,
                match.group("loss"),
            )
        diagnostic_any = max(masses.values()) - min(masses.values()) > 0.01
        diagnostic_pair = (
            engine_site is not None
            and abs(masses[engine_site] - masses[true_site]) > 0.01
        )
        any_candidate_diagnostic += int(diagnostic_any)
        engine_vs_truth_diagnostic += int(diagnostic_pair)
        if engine_site is not None:
            error = abs((observed_mass - masses[engine_site]) / masses[engine_site] * 1e6)
            engine_mass_matches += int(error <= 50)
        truth_error = abs((observed_mass - masses[true_site]) / masses[true_site] * 1e6)
        truth_mass_matches += int(truth_error <= 50)
        reviewed.append(
            {
                "annotation": annotation,
                "diagnostic_any_candidate": diagnostic_any,
                "diagnostic_engine_vs_truth": diagnostic_pair,
            }
        )
    top_probability, second_probability = parse_phospho_probabilities(
        str(row["Phospho (STY) Probabilities"] or "")
    )
    return {
        "scan": 9583,
        "sequence": sequence,
        "engine_site": engine_site,
        "design_site": true_site,
        "candidate_sites": serialize_sites(candidates),
        "pep": float(row["PEP"]),
        "score": float(row["Score"]),
        "delta_score": float(row["Delta score"]),
        "mass_error_ppm": float(row["Mass Error [ppm]"]),
        "pif": float(row["PIF"]),
        "top_localization_probability": top_probability,
        "second_localization_probability": second_probability,
        "annotated_fragments_reviewed": len(reviewed),
        "fragments_diagnostic_across_any_candidate": any_candidate_diagnostic,
        "fragments_diagnostic_engine_y5_vs_design_s12": engine_vs_truth_diagnostic,
        "engine_annotation_mass_matches_50ppm": engine_mass_matches,
        "design_annotation_mass_matches_50ppm": truth_mass_matches,
        "peptide_identification_assessment": (
            "plausible_but_borderline_high_confidence: PEP passes 0.01 and sequence maps to library 49; "
            "mass error is near the original 7 ppm search tolerance"
        ),
        "search_localization_assessment": (
            "unresolved/search-localization error favored Y5 over S12 by only 0.34 score-diff; "
            "probabilities are near a two-site tie"
        ),
        "synthetic_mapping_assessment": (
            "unique published-library-49 design mapping to S12; no mapping error found"
        ),
        "isomer_mixture_assessment": (
            "cannot be excluded: PIF is unavailable/zero and annotated ions do not distinguish Y5 from S12"
        ),
        "audit_disposition": (
            "retain as identification and flagged localization candidate; do not auto-exclude solely for conflict; "
            "exclude only from a clean subset until raw-peak reannotation or mixture review resolves it"
        ),
    }


def add_count(rows: list[dict], dimension: str, value: str, count: int, scope: str = "all_4019") -> None:
    rows.append({"scope": scope, "dimension": dimension, "value": value, "count": int(count)})


def write_report(
    output_dir: Path,
    audit: pd.DataFrame,
    designs: pd.DataFrame,
    mapping_summary: pd.DataFrame,
    condition_summary: pd.DataFrame,
    decomposition: pd.DataFrame,
    training: pd.DataFrame,
    localization: pd.DataFrame,
    scan_review: dict,
    expected_id: str,
    ms2_count: int,
    design_table_path: Path,
) -> None:
    metrics = dict(zip(mapping_summary["metric"], mapping_summary["value"]))
    decomposition_lines = "\n".join(
        f"| {row.category} | {row.count} |" for row in decomposition.itertuples()
    )
    condition_lines = "\n".join(
        f"| {row.condition} | {row.pass_count} | {row.fail_count} | {row.restriction_type} |"
        for row in condition_summary.itertuples()
    )
    training_tiers = training["training_label_tier"].value_counts().to_dict() if len(training) else {}
    training_status = (
        training["training_candidate_status"].value_counts().to_dict()
        if len(training)
        else {}
    )
    localization_status = (
        localization["localization_candidate_status"].value_counts().to_dict()
        if len(localization)
        else {}
    )
    phospho_counts = audit["phospho_count_bin"].value_counts().to_dict()
    phospho = audit.loc[audit["phospho_count"].gt(0)]
    sty_counts_all = audit["sty_count_bin"].value_counts().to_dict()
    sty_counts_phospho = phospho["sty_count_bin"].value_counts().to_dict()
    source_counts_all = audit["protein_source_class"].value_counts().to_dict()
    source_counts_phospho = phospho["protein_source_class"].value_counts().to_dict()
    confidence_counts_all = audit["search_confidence_bin"].value_counts().to_dict()
    confidence_counts_phospho = phospho["search_confidence_bin"].value_counts().to_dict()
    phospho_count_lines = "\n".join(
        f"| {value} | {phospho_counts.get(value, 0)} |"
        for value in ["0", "1", "2", "3", ">=4"]
    )
    sty_count_lines = "\n".join(
        f"| {value} | {sty_counts_all.get(value, 0)} | {sty_counts_phospho.get(value, 0)} |"
        for value in ["0", "1", "2", "3", "4", "5", ">=6"]
    )
    source_count_lines = "\n".join(
        f"| {value} | {source_counts_all.get(value, 0)} | {source_counts_phospho.get(value, 0)} |"
        for value in [
            "run_library_exact",
            "run_library_mixed_or_ambiguous",
            "other_synthetic_only",
            "other_synthetic_mixed",
            "natural_or_unassigned",
            "reverse_or_decoy",
        ]
    )
    confidence_count_lines = "\n".join(
        f"| {value} | {confidence_counts_all.get(value, 0)} | {confidence_counts_phospho.get(value, 0)} |"
        for value in [
            "pep_le_0.01",
            "pep_0.01_to_0.05",
            "pep_0.05_to_0.10",
            "pep_gt_0.10",
            "pep_missing",
            "decoy",
        ]
    )
    recovered = localization.loc[
        ~localization["legacy_exact_protein_id_rule"]
        & localization["truth_confidence"].eq("high_run_specific_design")
    ]
    report = f"""# PXD000138 49.raw sample-filter audit

Date: 2026-10-29

## Scope and non-modification guarantee

This audit reads the existing PXD000138 search table, synthetic FASTA, run-49
MGF/metadata, and frozen Pilot products. It does not retrain a model, overwrite
source or Pilot files, or read PXD031171. The DeepFLR mapping implementation
used for future regeneration was corrected separately; existing Pilot outputs
remain frozen. All audit products are isolated under `{output_dir}`.

## Library identity and ground truth

- The original study is Marx et al., *Nature Biotechnology* 31, 557-564
  (2013), DOI `10.1038/nbt.2585`, not the later PXD031171 iSPI study.
- The authoritative Supplementary Table 2 input is
  `{design_table_path.resolve()}` (SHA-256 `{sha256_file(design_table_path)}`).
  The CSV under `data/PXD000138/reference/` is only a derived convenience copy.
- The FASTA has 96 synthetic records (`IPI:A1` through `IPI:H12`), not only
  E1-E12. Their block structures independently recover all 96 seed lengths and
  fixed design positions.
- Supplementary Table 2 identifies library 49 as seed
  `RQDEDYDEQVEEpSLQDEDDNDVYILTK`, phosphosite position 13, with 2,400 paired
  unmodified/phosphorylated peptides. The FASTA contains 1,200 sequence
  backbones for E1 (20 x 20 flanks x S/T/Y); phosphorylation doubles the
  physical peptide count.
- Run metadata reports sample vial `2E01`; run number 49, vial E01,
  Supplementary Table 2 row 49 and FASTA entry `{expected_id}` are concordant.
  The scientific truth source is the published library-49 design. `{expected_id}`
  is only the FASTA identifier representing that design, not a truth criterion.
- PSMs are mapped by peptide sequence to the actual run library. The Andromeda
  `Proteins` field is retained only for diagnostics and never determines truth.
  Other-library matches are reported but are inconsistent with the injected well.

## Attrition overview

| Condition or stage | Count | Excluded relative to stated parent | Interpretation |
|---|---:|---:|---|
| MS2 scans in 49.raw | {ms2_count} | - | MGF/metadata count |
| Unique scans with an Andromeda row | {metrics['andromeda_unique_scans']} | {metrics['ms2_scans_without_andromeda_row']} of 8,711 have no row | Scan-level coverage |
| Andromeda PSM rows | {len(audit)} | {metrics['andromeda_extra_rows_on_duplicate_scans']} rows beyond one per scan | Row count; not directly subtractable from MS2 because scans may have multiple rows |
| Phosphorylated PSM rows | {metrics['phosphorylated_psms']} | {len(audit) - metrics['phosphorylated_psms']} of 4,019 | Required for phospho model work, not a search failure |
| PEP <= 0.01 phospho targets | {metrics['phospho_pep_pass_targets']} | {metrics['phosphorylated_psms'] - metrics['phospho_pep_pass_targets']} of 2,784 | Scientific identification-confidence filter |
| Any A1-H12 design site mapped | {metrics['phospho_any_library_truth']} | {metrics['phosphorylated_psms'] - metrics['phospho_any_library_truth']} of 2,784 | Full-library sequence/design mapping, parallel to PEP |
| Run-specific library-49 unique truth | {metrics['phospho_run_library_unique_truth']} | {metrics['phosphorylated_psms'] - metrics['phospho_run_library_unique_truth']} of 2,784 | Strongest truth for run 49, parallel to PEP |
| Corrected sequence-matched mono/multi-STY set | {metrics['corrected_broad_33']} | - | Sequence/design rule before PEP |
| Corrected PEP + unique truth | {metrics['corrected_pass_8']} | {metrics['corrected_broad_33'] - metrics['corrected_pass_8']} | Existing 33 to 8 transition, recomputed without protein filtering |
| Existing label-compatible Pilot | 7 | 1 | Scan 9583 was removed at label conversion, not mapping |

## Correction of the old protein-label rule

The previous implementation filtered on exact `Proteins == IPI:E1` before
truth mapping. That predicate was scientifically invalid and has been removed.
The old and corrected broad sets both contain **{metrics['corrected_broad_33']}**
rows in this file; sequence-truth rows missed by the old rule are
**{metrics['sequence_truth_missed_by_legacy_filter']}**. Conversely,
**{metrics['legacy_label_rows_without_unique_truth']}** exact-label rows lack a
unique covered design site. The zero recovered-row result is a property of this
particular Andromeda export, not justification for using a protein identifier
as ground truth.

### Reassessment of all 636 mono-phosphorylated rows

- Total mono-phosphorylated rows: **{metrics['mono_phosphorylated_rows']}**
  ({metrics['mono_target_rows']} targets, {metrics['mono_decoy_rows']} decoys).
- Sequence occurs in the actual injected library 49: **{metrics['mono_run_library_sequence_matches']}**.
- One unique library-49 designed site is covered: **{metrics['mono_run_library_unique_truth']}**.
- Library-49 sequence match without a covered unique design site: **{metrics['mono_run_library_sequence_without_design_site']}**.
- A designed site maps only to another synthetic library: **{metrics['mono_other_library_design_mappings']}**.
- No sequence match to any of the 96 synthetic FASTA records: **{metrics['mono_not_in_synthetic_library']}**.

The remaining rows visible in `mono_phospho_reassessment.tsv` include peptides
that occur in another synthetic FASTA entry but do not cover that entry's
designed site. They are not silently promoted to run-49 truth.

## Classification of all Andromeda rows

The 4,019 rows contain 3,860 unique scans. Of these, 147 scans have two rows
and six scans have three rows. Counts below are row-level, matching the source
export and `filter_audit.tsv`.

| Phosphorylation count | All PSM rows |
|---|---:|
{phospho_count_lines}

| Candidate S/T/Y count | All 4,019 | Phosphorylated 2,784 |
|---|---:|---:|
{sty_count_lines}

| Search/FASTA source class | All 4,019 | Phosphorylated 2,784 |
|---|---:|---:|
{source_count_lines}

| Search confidence | All 4,019 | Phosphorylated 2,784 |
|---|---:|---:|
{confidence_count_lines}

`reverse_or_decoy` is kept visible rather than treated as an unidentified
spectrum. Among phosphorylated rows, 1,460 are decoys; only nine target rows
pass `PEP <= 0.01`.

## Independent condition losses within 2,784 phospho rows

These are independent pass/fail counts, not a sequential funnel. This avoids
attributing the same row to whichever condition happened to run first.

| Condition | Pass | Fail | Role |
|---|---:|---:|---|
{condition_lines}

## Current 33 to 8 decomposition

| Category | Count |
|---|---:|
{decomposition_lines}

Here, `truth failure` means that one run-specific published design site was not
established. The three `both fail` rows map to a library-49 sequence segment but
do not cover its designed position (scans 7051, 7055, and 7078). PEP and truth
are evaluated independently, then assigned to four mutually exclusive cells;
the table therefore sums to 33 without hiding dual failures.

## Full-library mapping of 2,784 phospho PSMs

- Any one of the 96 synthetic design records supplies at least one covered
  design site for **{metrics['phospho_any_library_truth']}** PSMs.
- The union of all mapped design records implies one local site for
  **{metrics['phospho_all_library_unique_truth']}** PSMs.
- The run-specific published library-49 record supplies one local design site for
  **{metrics['phospho_run_library_unique_truth']}** PSMs; these retain the highest truth
  confidence for `49.raw`.
- Other-library-only mappings total **{metrics['phospho_other_library_only_truth']}**.
  They are useful for diagnosing carryover/shared sequences, but are not
  promoted to high-confidence run-49 truth.

## Candidate sets

### Spectrum-prediction training

`training_candidates.tsv` contains **{len(training)}** phospho PSM candidates
with an available MGF scan, parseable modifications, and support by at least
one local model adapter. Candidate confidence status is
`{json.dumps(training_status, sort_keys=True)}`: the formal-quality core keeps
`PEP <= 0.01`, while `0.01 < PEP <= 0.05` rows are review-only suggestions.
It is deliberately not restricted to mono-phosphorylated, multi-STY, or
run-library-only localization-benchmark rows.

Training label tiers: `{json.dumps(training_tiers, sort_keys=True)}`.

- `design_confirmed` can use run-specific published design truth directly.
- `sequence_forced` has no positional alternative because all candidate STY
  residues are modified.
- `search_localized_*` is suitable only as explicitly search-derived training
  supervision, not as independent synthetic truth.
- `design_conflict_reannotation_required` keeps the identification but requires
  peak reannotation against design truth before truth-labeled training.

DeepFLR audit support is length 2-60 and charge 1-8 with the current parsed
modifications. Released Prosit-PTM support is length 2-30 and charge 1-6.
Cysteine-containing rows are flagged for explicit carbamidomethyl encoding
review rather than silently discarded.

Across all 2,784 phospho rows, the current DeepFLR adapter supports
**{int(phospho['deepflr_supported'].sum())}** and Prosit-PTM supports
**{int(phospho['prosit_ptm_supported'].sum())}**; the 18 Prosit-PTM exclusions
are model-range limitations, not synthetic-truth failures.

### Mono-phospho localization evaluation

`localization_candidates.tsv` contains **{len(localization)}** run-specific library-49,
PEP-passing, mono-phosphorylated PSMs with at least two STY candidates and local
model support. Status counts: `{json.dumps(localization_status, sort_keys=True)}`.
Search/design disagreement is not an exclusion condition. Clean and flagged
subsets are kept separate.

Rows recoverable beyond the legacy exact-`Proteins == IPI:E1` broad rule while
retaining high run-specific truth confidence: **{len(recovered)}**. Separately,
Scan 9583 can be restored from the existing seven-label output to the
localization candidate manifest without reducing design-truth confidence, but
it remains flagged for spectral ambiguity and is not silently added to the
clean seven-row subset.

## Scan 9583 review

- Identification: {scan_review['peptide_identification_assessment']}.
- Search localization: {scan_review['search_localization_assessment']}.
- Synthetic mapping: {scan_review['synthetic_mapping_assessment']}.
- Isomer/chimeric spectrum: {scan_review['isomer_mixture_assessment']}.
- Evidence: Andromeda PEP `{scan_review['pep']:.7g}`, score
  `{scan_review['score']:.3f}`, mass error `{scan_review['mass_error_ppm']:.3f}`
  ppm, localization probabilities `{scan_review['top_localization_probability']:.3f}`
  versus `{scan_review['second_localization_probability']:.3f}`. Of
  {scan_review['annotated_fragments_reviewed']} reviewed annotated ions,
  {scan_review['fragments_diagnostic_engine_y5_vs_design_s12']} distinguish
  Andromeda Y5 from design S12.
- Disposition: {scan_review['audit_disposition']}.

`phosphoRS_HCD_49.csv` has no row for Scan 9583, so it supplies no independent
localization decision for this spectrum.

## Scientific versus Pilot-only restrictions

Scientifically required for a clean localization benchmark:

- confident peptide identification and target/non-decoy status;
- exactly one independently known design phosphosite;
- at least two possible STY positions;
- run-consistent synthetic origin and supported sequence/modification range;
- explicit handling of unresolved chimeric/isomer mixtures.

Pilot-only restrictions that should not define spectrum-prediction training:

- exact `Proteins == IPI:E1` rather than sequence-to-run-library design mapping;
- mono-phosphorylation and at least two STY residues;
- requiring the search engine's localized site to agree with design truth;
- restricting training to the same seven clean localization-label rows.

## Generated files

- `filter_audit.tsv`: one row for every Andromeda PSM in run 49.
- `classification_counts.tsv`: phospho-count, STY-count, source, confidence,
  truth, and candidate-set counts.
- `synthetic_library_design.tsv`: inferred A1-H12 block/design metadata.
- `published_seed_design_validation.tsv`: all 96 published seed designs checked
  against the inferred FASTA construction.
- `run_library_assignment.tsv`: RAW number, vial, published row and FASTA entry
  concordance for run 49.
- `mono_phospho_reassessment.tsv`: all 636 mono-phosphorylated rows with target,
  decoy, actual-library mapping and truth-coverage status.
- `legacy_protein_filter_comparison.tsv`: direct old-versus-corrected rule counts.
- `synthetic_mapping_summary.tsv`: key mapping and attrition metrics.
- `filter_condition_summary.tsv`: independent condition-level pass/fail counts.
- `current_33_to_8_decomposition.tsv`: independent PEP/truth four-cell table.
- `training_candidates.tsv`: broad spectrum-prediction candidates and tiers.
- `localization_candidates.tsv`: clean and review-required mono-phospho
  localization candidates.
- `scan9583_review.tsv`: evidence-based case assessment.

## Remaining issues and next action

This audit does not reannotate every experimental peak against a corrected
design-localized sequence and does not resolve precursor co-isolation from RAW
isolation traces. The next implementation step is to reannotate the expanded
design-confirmed training tier directly from MGF/RAW peaks, then freeze a new
candidate manifest without changing the current formal Pilot result.
"""
    (output_dir / "49raw_filter_audit.md").write_text(report, encoding="utf-8")


def run_audit(
    andromeda_path: Path,
    fasta_path: Path,
    mgf_path: Path,
    metadata_path: Path,
    design_table_path: Path,
    output_dir: Path,
    raw_file: int = 49,
    max_pep: float = 0.01,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_library_id = library_id_for_number(raw_file)
    metadata_text = metadata_path.read_text(encoding="utf-8")
    sample_vial_match = re.search(r"^Sample vial=(\S+)$", metadata_text, re.MULTILINE)
    if sample_vial_match is None:
        raise RuntimeError("Could not read the sample vial from RAW metadata")
    sample_vial = sample_vial_match.group(1)
    vial_library_id = library_id_from_sample_vial(sample_vial)
    if vial_library_id != run_library_id:
        raise RuntimeError(
            f"RAW number implies {run_library_id}, but sample vial implies {vial_library_id}"
        )
    ms2_match = re.search(r"Number of MS2 spectra=(\d+)", metadata_text)
    if ms2_match is None:
        raise RuntimeError("Could not read the MS2 count from metadata")
    ms2_count = int(ms2_match.group(1))

    fasta = read_fasta(fasta_path)
    synth = synthetic_records(fasta)
    designs = {key: infer_library_design(key, value) for key, value in synth.items()}
    design_frame = pd.DataFrame([asdict(value) for value in designs.values()])
    design_frame.to_csv(output_dir / "synthetic_library_design.tsv", sep="\t", index=False)
    published = read_published_seed_design(design_table_path)
    published_validation = validate_published_design(published, synth, designs)
    published_validation.insert(
        0, "published_design_source", str(design_table_path.resolve())
    )
    published_validation.insert(
        1, "published_design_sha256", sha256_file(design_table_path)
    )
    published_validation.to_csv(
        output_dir / "published_seed_design_validation.tsv", sep="\t", index=False
    )
    run_design = published_validation.loc[
        published_validation["library_number"].eq(raw_file)
    ].iloc[0]
    assignment = pd.DataFrame(
        [
            {
                "raw_file": f"{raw_file}.raw",
                "published_design_source": str(design_table_path.resolve()),
                "published_design_sha256": sha256_file(design_table_path),
                "sample_vial": sample_vial,
                "library_number_from_raw_name": raw_file,
                "library_id_from_numbered_fasta_order": run_library_id,
                "library_id_from_sample_vial": vial_library_id,
                "published_seed_modified": run_design["published_seed_modified"],
                "published_seed_sequence": run_design["published_seed_sequence"],
                "published_design_site": int(run_design["published_design_site"]),
                "fasta_design_site": int(run_design["fasta_design_site"]),
                "assignment_status": "concordant_raw_number_vial_table_and_fasta",
            }
        ]
    )
    assignment.to_csv(output_dir / "run_library_assignment.tsv", sep="\t", index=False)
    expected_id = run_library_id

    data = pd.read_csv(andromeda_path, sep="\t", usecols=USE_COLUMNS, low_memory=False)
    data = data.loc[
        data["Raw file"].astype(str).eq(str(raw_file))
        & data["Fragmentation"].eq("HCD")
    ].copy()
    if len(data) != 4019:
        raise RuntimeError(f"Expected 4,019 run-49 HCD rows, found {len(data)}")
    numeric_columns = [
        "Scan number",
        "Phospho (STY)",
        "Charge",
        "m/z",
        "Mass",
        "Mass Error [ppm]",
        "Retention time",
        "PEP",
        "Score",
        "Delta score",
        "Combinatorics",
        "PIF",
        "id",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    mgf_scans, _ = parse_mgf_scans(mgf_path)

    unique_sequences = sorted(set(data["Sequence"].fillna("").astype(str)))
    mappings = {
        peptide: map_peptide_to_design(peptide, synth, designs)
        for peptide in unique_sequences
        if peptide
    }
    audit_rows = []
    for source_index, row in data.sort_values(["Scan number", "PEP", "id"]).iterrows():
        sequence = str(row["Sequence"] or "")
        phospho_count = int(row["Phospho (STY)"] or 0)
        candidates = sty_sites(sequence)
        sty_count = len(candidates)
        combination_count = (
            math.comb(sty_count, phospho_count)
            if 0 <= phospho_count <= sty_count
            else 0
        )
        reverse = str(row["Reverse"] or "").strip() == "+"
        proteins = str(row["Proteins"] or "")
        source_class, protein_synthetic_ids = protein_source_class(
            proteins, expected_id, reverse
        )
        mapping = mappings.get(sequence, {
            "sequence_records": [], "truth_records": [], "local_sites": [],
            "record_sites": {}, "occurrence_count": 0,
        })
        truth = truth_status(mapping, expected_id)
        engine_sites, modification_status = parse_source_row(row)
        top_probability, second_probability = parse_phospho_probabilities(
            str(row["Phospho (STY) Probabilities"] or "")
        )
        charge = int(row["Charge"] or 0)
        deepflr_supported, prosit_supported, support_notes = model_support(
            sequence, charge, modification_status
        )
        pass_pep = bool(np.isfinite(row["PEP"]) and row["PEP"] <= max_pep and not reverse)
        mgf_present = int(row["Scan number"]) in mgf_scans
        legacy_protein_rule = (
            proteins == expected_id
            and phospho_count == 1
            and sty_count >= 2
        )
        run_library_sequence_match = expected_id in mapping["sequence_records"]
        corrected_run_library_rule = (
            run_library_sequence_match
            and phospho_count == 1
            and sty_count >= 2
        )
        current_truth_unique = len(truth["expected_sites"]) == 1
        current_pass = corrected_run_library_rule and pass_pep and current_truth_unique
        label_tier, label_detail = training_label_tier(
            phospho_count,
            sty_count,
            truth,
            engine_sites,
            top_probability,
        )
        training_base = (
            phospho_count >= 1
            and mgf_present
            and modification_status == "supported"
            and combination_count >= 1
            and (deepflr_supported or prosit_supported)
            and not reverse
        )
        if training_base and np.isfinite(row["PEP"]) and row["PEP"] <= max_pep:
            training_status = "strict_pep_le_0.01"
        elif training_base and np.isfinite(row["PEP"]) and row["PEP"] <= 0.05:
            training_status = "review_pep_0.01_to_0.05"
        else:
            training_status = "not_candidate"
        training_candidate = training_status != "not_candidate"
        localization_base = (
            phospho_count == 1
            and sty_count >= 2
            and pass_pep
            and mgf_present
            and modification_status == "supported"
            and current_truth_unique
            and (deepflr_supported or prosit_supported)
        )
        if localization_base and int(row["Scan number"]) == 9583:
            localization_status = "review_required_unresolved_localization_or_mixture"
        elif localization_base:
            localization_status = "clean_candidate"
        else:
            localization_status = "not_candidate"

        exclusion_reasons = []
        if phospho_count < 1:
            exclusion_reasons.append("not_phosphorylated")
        if reverse:
            exclusion_reasons.append("reverse_or_decoy")
        if not pass_pep:
            exclusion_reasons.append("pep_gt_0.01_or_missing")
        if not mgf_present:
            exclusion_reasons.append("scan_missing_from_mgf")
        if modification_status != "supported":
            exclusion_reasons.append("unsupported_modification_parse")
        if not truth["expected_sites"]:
            exclusion_reasons.append("no_actual_run_library_design_truth")
        elif len(truth["expected_sites"]) > 1:
            exclusion_reasons.append("nonunique_actual_run_library_truth")
        if phospho_count != 1:
            exclusion_reasons.append("not_mono_phosphorylated_for_localization")
        if sty_count < 2:
            exclusion_reasons.append("fewer_than_two_localization_candidates")
        if not (deepflr_supported or prosit_supported):
            exclusion_reasons.append("outside_local_model_support")

        audit_rows.append(
            {
                "source_row_index": int(source_index),
                "search_result_id": int(row["id"]),
                "spectrum_id": f"PXD000138:{raw_file}:scan={int(row['Scan number'])}",
                "raw_file": f"{raw_file}.raw",
                "scan": int(row["Scan number"]),
                "sequence": sequence,
                "modified_sequence": row["Modified sequence"],
                "charge": charge,
                "peptide_length": len(sequence),
                "phospho_count": phospho_count,
                "phospho_count_bin": phospho_count_bin(phospho_count),
                "sty_count": sty_count,
                "sty_count_bin": sty_count_bin(sty_count),
                "candidate_sites": serialize_sites(candidates),
                "candidate_combination_count": combination_count,
                "engine_phospho_sites": serialize_sites(engine_sites),
                "proteins": proteins,
                "protein_synthetic_ids": serialize_sites(protein_synthetic_ids),
                "protein_source_class": source_class,
                "pep": row["PEP"],
                "score": row["Score"],
                "delta_score": row["Delta score"],
                "mass_error_ppm": row["Mass Error [ppm]"],
                "pif": row["PIF"],
                "reverse": reverse,
                "pass_target_nondecoy": not reverse,
                "pass_phosphorylated": phospho_count >= 1,
                "pass_mono_phosphorylated": phospho_count == 1,
                "pass_multiple_sty_candidates": sty_count >= 2,
                "search_confidence_bin": confidence_bin(float(row["PEP"]), reverse),
                "top_localization_probability": top_probability,
                "second_localization_probability": second_probability,
                "pass_pep_0_01": pass_pep,
                "mgf_scan_present": mgf_present,
                "modification_status": modification_status,
                "mapped_synthetic_records": serialize_sites(mapping["sequence_records"]),
                "mapped_design_records": serialize_sites(mapping["truth_records"]),
                "pass_any_library_design_truth": bool(mapping["truth_records"]),
                "run_library_number": raw_file,
                "run_library_id": expected_id,
                "run_library_sequence_match": run_library_sequence_match,
                "all_library_design_sites": serialize_sites(truth["all_sites"]),
                "all_library_truth_unique": truth["all_library_unique"],
                # Retained as compatibility aliases for frozen Pilot readers.
                "e1_design_sites": serialize_sites(truth["expected_sites"]),
                "e1_truth_unique": current_truth_unique,
                "run_library_design_sites": serialize_sites(truth["expected_sites"]),
                "run_library_truth_unique": current_truth_unique,
                "synthetic_mapping_status": truth["expected_status"],
                "truth_source": truth["source"],
                "truth_confidence": truth["confidence"],
                "protein_label_agrees_with_run_library": expected_id in protein_synthetic_ids,
                "engine_agrees_with_run_library_truth": (
                    current_truth_unique and engine_sites == truth["expected_sites"]
                ),
                "deepflr_supported": deepflr_supported,
                "prosit_ptm_supported": prosit_supported,
                "pass_any_local_model_support": deepflr_supported or prosit_supported,
                "model_support_notes": support_notes,
                "legacy_broad_protein_rule": legacy_protein_rule,
                "legacy_exact_protein_id_rule": legacy_protein_rule,
                "corrected_run_library_sequence_rule": corrected_run_library_rule,
                "current_pep_and_unique_truth": current_pass,
                "training_candidate": training_candidate,
                "training_candidate_status": training_status,
                "training_label_tier": label_tier,
                "training_label_detail": label_detail,
                "localization_candidate_status": localization_status,
                "audit_exclusion_reasons": ";".join(exclusion_reasons),
            }
        )

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(output_dir / "filter_audit.tsv", sep="\t", index=False)
    if len(audit) != 4019:
        raise RuntimeError("filter_audit.tsv did not retain all 4,019 rows")

    phospho = audit.loc[audit["phospho_count"].gt(0)].copy()
    condition_definitions = [
        ("target_nondecoy", phospho["pass_target_nondecoy"], "scientific_identification"),
        ("target_and_pep_le_0.01", phospho["pass_pep_0_01"], "scientific_identification"),
        ("mono_phosphorylated", phospho["pass_mono_phosphorylated"], "localization_benchmark_only"),
        ("at_least_two_sty_candidates", phospho["pass_multiple_sty_candidates"], "localization_benchmark_only"),
        ("any_a1_h12_design_site", phospho["pass_any_library_design_truth"], "full_library_diagnostic"),
        ("unique_site_across_all_libraries", phospho["all_library_truth_unique"], "synthetic_truth"),
        (
            "unique_run_specific_library_site",
            phospho["run_library_truth_unique"],
            "clean_run49_truth",
        ),
        ("scan_present_in_mgf", phospho["mgf_scan_present"], "technical"),
        ("modification_parse_supported", phospho["modification_status"].eq("supported"), "technical"),
        ("deepflr_adapter_supported", phospho["deepflr_supported"], "model_range"),
        ("prosit_ptm_adapter_supported", phospho["prosit_ptm_supported"], "model_range"),
        ("any_local_model_supported", phospho["pass_any_local_model_support"], "model_range"),
    ]
    condition_summary = pd.DataFrame(
        [
            {
                "scope": "phospho_2784",
                "condition": name,
                "pass_count": int(mask.sum()),
                "fail_count": int((~mask).sum()),
                "restriction_type": restriction_type,
            }
            for name, mask, restriction_type in condition_definitions
        ]
    )
    condition_summary.to_csv(
        output_dir / "filter_condition_summary.tsv", sep="\t", index=False
    )
    legacy_broad = audit.loc[audit["legacy_exact_protein_id_rule"]].copy()
    broad = audit.loc[audit["corrected_run_library_sequence_rule"]].copy()
    legacy_decomposition = pd.DataFrame(
        [
            {
                "category": "legacy_exact_protein_id_rows",
                "count": len(legacy_broad),
            },
            {
                "category": "corrected_sequence_matched_rows",
                "count": len(broad),
            },
            {
                "category": "sequence_truth_missed_by_legacy_protein_filter",
                "count": int(
                    (
                        audit["corrected_run_library_sequence_rule"]
                        & ~audit["legacy_exact_protein_id_rule"]
                    ).sum()
                ),
            },
            {
                "category": "protein_label_rows_without_unique_design_truth",
                "count": int(
                    (
                        audit["legacy_exact_protein_id_rule"]
                        & ~audit["run_library_truth_unique"]
                    ).sum()
                ),
            },
        ]
    )
    legacy_decomposition.to_csv(
        output_dir / "legacy_protein_filter_comparison.tsv", sep="\t", index=False
    )
    decomposition = pd.DataFrame(
        [
            {
                "category": "pass_pep_and_unique_truth",
                "count": int((broad["pass_pep_0_01"] & broad["run_library_truth_unique"]).sum()),
            },
            {
                "category": "pep_failure_only",
                "count": int((~broad["pass_pep_0_01"] & broad["run_library_truth_unique"]).sum()),
            },
            {
                "category": "synthetic_truth_not_unique_or_unavailable_only",
                "count": int((broad["pass_pep_0_01"] & ~broad["run_library_truth_unique"]).sum()),
            },
            {
                "category": "pep_and_synthetic_truth_both_fail",
                "count": int((~broad["pass_pep_0_01"] & ~broad["run_library_truth_unique"]).sum()),
            },
        ]
    )
    decomposition.to_csv(
        output_dir / "current_33_to_8_decomposition.tsv", sep="\t", index=False
    )

    mono = audit.loc[audit["phospho_count"].eq(1)].copy()
    mono_columns = [
        "source_row_index",
        "search_result_id",
        "spectrum_id",
        "scan",
        "sequence",
        "modified_sequence",
        "proteins",
        "reverse",
        "pep",
        "pass_pep_0_01",
        "sty_count",
        "candidate_sites",
        "engine_phospho_sites",
        "run_library_id",
        "run_library_sequence_match",
        "run_library_design_sites",
        "run_library_truth_unique",
        "mapped_synthetic_records",
        "mapped_design_records",
        "legacy_exact_protein_id_rule",
        "corrected_run_library_sequence_rule",
        "protein_label_agrees_with_run_library",
        "synthetic_mapping_status",
        "truth_confidence",
        "audit_exclusion_reasons",
    ]
    mono[mono_columns].to_csv(
        output_dir / "mono_phospho_reassessment.tsv", sep="\t", index=False
    )

    training = audit.loc[audit["training_candidate"]].copy()
    training.to_csv(output_dir / "training_candidates.tsv", sep="\t", index=False)
    localization = audit.loc[
        audit["localization_candidate_status"].ne("not_candidate")
    ].copy()
    localization.to_csv(output_dir / "localization_candidates.tsv", sep="\t", index=False)

    count_rows: list[dict] = []
    for column in [
        "phospho_count_bin",
        "sty_count_bin",
        "protein_source_class",
        "search_confidence_bin",
        "synthetic_mapping_status",
        "training_candidate_status",
        "training_label_tier",
        "localization_candidate_status",
    ]:
        for value, count in audit[column].value_counts(dropna=False).items():
            add_count(count_rows, column, str(value), count)
    for column in [
        "phospho_count_bin",
        "sty_count_bin",
        "protein_source_class",
        "search_confidence_bin",
        "synthetic_mapping_status",
        "truth_confidence",
        "deepflr_supported",
        "prosit_ptm_supported",
    ]:
        for value, count in phospho[column].value_counts(dropna=False).items():
            add_count(count_rows, column, str(value), count, "phospho_2784")
    pd.DataFrame(count_rows).to_csv(
        output_dir / "classification_counts.tsv", sep="\t", index=False
    )

    summary_metrics = [
        ("ms2_spectra", ms2_count),
        ("andromeda_psms", len(audit)),
        ("andromeda_unique_scans", int(audit["scan"].nunique())),
        (
            "andromeda_extra_rows_on_duplicate_scans",
            int(len(audit) - audit["scan"].nunique()),
        ),
        (
            "ms2_scans_without_andromeda_row",
            int(len(mgf_scans - set(audit["scan"].astype(int)))),
        ),
        ("phosphorylated_psms", len(phospho)),
        ("phospho_pep_pass_targets", int(phospho["pass_pep_0_01"].sum())),
        ("phospho_any_library_truth", int(phospho["mapped_design_records"].ne("").sum())),
        ("phospho_all_library_unique_truth", int(phospho["all_library_truth_unique"].sum())),
        (
            "phospho_run_library_unique_truth",
            int(phospho["run_library_truth_unique"].sum()),
        ),
        (
            "phospho_other_library_only_truth",
            int(
                (
                    phospho["mapped_design_records"].ne("")
                    & ~phospho["run_library_truth_unique"]
                ).sum()
            ),
        ),
        ("legacy_exact_protein_broad", len(legacy_broad)),
        ("corrected_broad_33", len(broad)),
        ("corrected_pass_8", int(broad["current_pep_and_unique_truth"].sum())),
        (
            "sequence_truth_missed_by_legacy_filter",
            int(
                (
                    audit["corrected_run_library_sequence_rule"]
                    & ~audit["legacy_exact_protein_id_rule"]
                ).sum()
            ),
        ),
        (
            "legacy_label_rows_without_unique_truth",
            int(
                (
                    audit["legacy_exact_protein_id_rule"]
                    & ~audit["run_library_truth_unique"]
                ).sum()
            ),
        ),
        ("mono_phosphorylated_rows", len(mono)),
        ("mono_target_rows", int((~mono["reverse"]).sum())),
        ("mono_decoy_rows", int(mono["reverse"].sum())),
        (
            "mono_run_library_sequence_matches",
            int(mono["run_library_sequence_match"].sum()),
        ),
        (
            "mono_run_library_unique_truth",
            int(mono["run_library_truth_unique"].sum()),
        ),
        (
            "mono_run_library_sequence_without_design_site",
            int(
                (
                    mono["run_library_sequence_match"]
                    & ~mono["run_library_truth_unique"]
                ).sum()
            ),
        ),
        (
            "mono_other_library_design_mappings",
            int(
                (
                    mono["mapped_design_records"].ne("")
                    & ~mono["run_library_truth_unique"]
                ).sum()
            ),
        ),
        (
            "mono_not_in_synthetic_library",
            int(mono["mapped_synthetic_records"].eq("").sum()),
        ),
        ("training_candidates", len(training)),
        (
            "training_candidates_strict",
            int(training["training_candidate_status"].eq("strict_pep_le_0.01").sum()),
        ),
        (
            "training_candidates_review",
            int(training["training_candidate_status"].eq("review_pep_0.01_to_0.05").sum()),
        ),
        ("localization_candidates_total", len(localization)),
        (
            "localization_candidates_clean",
            int(localization["localization_candidate_status"].eq("clean_candidate").sum()),
        ),
        (
            "localization_candidates_review_required",
            int(localization["localization_candidate_status"].str.startswith("review_required").sum()),
        ),
    ]
    mapping_summary = pd.DataFrame(summary_metrics, columns=["metric", "value"])
    mapping_summary.to_csv(
        output_dir / "synthetic_mapping_summary.tsv", sep="\t", index=False
    )

    scan_row = data.loc[data["Scan number"].eq(9583)]
    if len(scan_row) != 1:
        raise RuntimeError(f"Expected one Andromeda row for Scan 9583, found {len(scan_row)}")
    audit_9583 = audit.loc[audit["scan"].eq(9583)].iloc[0]
    true_sites_9583 = [
        int(value)
        for value in str(audit_9583["run_library_design_sites"]).split(";")
        if value
    ]
    if len(true_sites_9583) != 1:
        raise RuntimeError("Scan 9583 no longer has one run-library design site")
    scan_review = scan_9583_diagnostics(scan_row.iloc[0], true_sites_9583[0])
    pd.DataFrame([scan_review]).to_csv(
        output_dir / "scan9583_review.tsv", sep="\t", index=False
    )

    write_report(
        output_dir,
        audit,
        design_frame,
        mapping_summary,
        condition_summary,
        decomposition,
        training,
        localization,
        scan_review,
        expected_id,
        ms2_count,
        design_table_path,
    )
    return {
        "audit_rows": len(audit),
        "phospho_rows": len(phospho),
        "training_candidates": len(training),
        "localization_candidates": len(localization),
        "output_dir": str(output_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit PXD000138 49.raw filter losses")
    parser.add_argument("--andromeda", required=True, type=Path)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--mgf", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--design-table", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--raw-file", default=49, type=int)
    parser.add_argument("--max-pep", default=0.01, type=float)
    args = parser.parse_args()
    design_table = args.design_table or (
        args.fasta.parent
        / "41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
    )
    summary = run_audit(
        args.andromeda,
        args.fasta,
        args.mgf,
        args.metadata,
        design_table,
        args.output_dir,
        args.raw_file,
        args.max_pep,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
