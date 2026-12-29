#!/usr/bin/env python3
"""Preprocess the PXD031171 iSPI phosphoserine benchmark.

The published mzIdentML passThreshold flag defines the identification cohort.
Synthetic-design truth is reconstructed independently from Supplementary Table 1
and is never taken from the search-engine localization.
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
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from pipelines.prepare_data.pxd031171.xlsx_stream import iter_sheet_rows


ROOT = DATA
DATA_ROOT = ROOT / "data/PXD031171"
RAW_ROOT = DATA_ROOT / "data/PXD031171"
REFERENCE_ROOT = DATA_ROOT / "reference"
OUTPUT_ROOT = ROOT / "results/PXD031171/formal"
DESIGN_XLSX = REFERENCE_ROOT / "41592_2022_1638_MOESM4_ESM.xlsx"
RUN_XLSX = REFERENCE_ROOT / "41592_2022_1638_MOESM6_ESM.xlsx"
MAIN_RUNS = ("ea06331", "ea06335", "ea06339")
SUPPORTED_MODS = {"UNIMOD:21": "ph", "UNIMOD:35": "ox"}
SCAN_RE = re.compile(r"(?:^|\s)scan=(\d+)(?:\s|$)")
OLS_RE = re.compile(r"(?:^|\|)OLS(\d+)(?:\||$)")


DESIGN_FIELDS = [
    "construct_id",
    "accession",
    "subpool",
    "design_sequence",
    "unmodified_sequence",
    "truth_construct_position",
    "truth_residue",
    "source",
]

TRUTH_PEPTIDE_FIELDS = [
    "subpool",
    "peptide_sequence",
    "construct_ids",
    "truth_peptide_sites",
    "missed_cleavages",
    "mapping_status",
]

RUN_FIELDS = [
    "run_id",
    "raw_file",
    "instrument",
    "resolution",
    "subpool",
    "label",
    "collision",
    "faims_cv",
    "main_six_tool_cohort",
]

SPECTRUM_INDEX_FIELDS = [
    "spectrum_id",
    "raw_file",
    "scan_number",
    "title",
    "rt_seconds",
    "precursor_mz",
    "precursor_charge",
    "peak_count",
    "source_mgf",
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

IDENTIFICATION_FIELDS = [
    "psm_id",
    "spectrum_id",
    "run_id",
    "raw_file",
    "scan_number",
    "rank",
    "pass_threshold",
    "target_decoy",
    "sequence",
    "modified_sequence",
    "charge",
    "precursor_mz",
    "calculated_mz",
    "phospho_count",
    "oxidation_sites",
    "engine_phosphosites",
    "unsupported_modifications",
    "protein_accessions",
    "matched_peaks",
    "xcorr",
    "deltacn",
    "spscore",
    "sprank",
    "subpool",
    "label",
    "collision",
    "truth_construct_ids",
    "truth_peptide_sites",
    "truth_mapping_status",
    "main_cohort",
    "benchmark_eligible",
    "exclusion_reason",
]

BENCHMARK_FIELDS = [
    "psm_id",
    "spectrum_id",
    "raw_file",
    "scan_number",
    "sequence",
    "modified_sequence",
    "charge",
    "precursor_mz",
    "phospho_count",
    "candidate_STY_sites",
    "candidate_STY_count",
    "candidate_combination_count",
    "fragmentation",
    "retention_time",
    "search_score",
    "pep",
    "psm_qvalue",
    "identification_branch",
    "engine_phosphosites",
    "localization_disagreement",
    "truth_construct_ids",
    "ground_truth_site",
    "ground_truth_residue",
    "truth_mapping_status",
    "split",
]

EVALUATION_FIELDS = [
    "psm_id",
    "spectrum_id",
    "raw_file",
    "scan_number",
    "sequence",
    "truth_construct_ids",
    "ground_truth_site",
    "ground_truth_residue",
    "truth_mapping_status",
    "engine_phosphosites",
    "engine_localization_correct",
    "split",
]

FEATURE_FIELDS = [
    "psm_id",
    "spectrum_id",
    "raw_file",
    "scan_number",
    "target_decoy",
    "sequence",
    "charge",
    "precursor_mz",
    "calculated_mz",
    "mass_error_da",
    "matched_peaks",
    "xcorr",
    "deltacn",
    "spscore",
    "sprank",
    "pass_threshold",
]

FILTER_AUDIT_FIELDS = [
    "psm_id",
    "run_id",
    "spectrum_id",
    "target_decoy",
    "sequence",
    "included",
    "first_exclusion_reason",
    "all_exclusion_reasons",
]

SPLIT_FIELDS = [
    "psm_id",
    "spectrum_id",
    "sequence",
    "truth_construct_ids",
    "component_id",
    "split",
]


@dataclass(frozen=True)
class TruthMapping:
    construct_ids: tuple[str, ...]
    truth_sites: tuple[int, ...]
    missed_cleavages: tuple[int, ...]
    status: str


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_xlsx_dicts(path: Path, sheet: str):
    rows = iter_sheet_rows(path, sheet)
    header = next(rows)
    for values in rows:
        if not any(values):
            continue
        padded = values + [""] * (len(header) - len(values))
        yield dict(zip(header, padded))


def write_tsv(path: Path, rows, fields: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def read_tsv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def tryptic_peptides(
    sequence: str, truth_position: int, max_missed: int = 2, min_length: int = 7
):
    """Yield truth-containing tryptic peptides; cleavage ignores Pro exceptions."""
    cuts = [0]
    cuts.extend(index for index, residue in enumerate(sequence, 1) if residue in "KR")
    if cuts[-1] != len(sequence):
        cuts.append(len(sequence))
    for start_index in range(len(cuts) - 1):
        for missed in range(max_missed + 1):
            end_index = start_index + missed + 1
            if end_index >= len(cuts):
                continue
            start = cuts[start_index]
            end = cuts[end_index]
            if not (start < truth_position <= end):
                continue
            peptide = sequence[start:end]
            if len(peptide) < min_length:
                continue
            yield peptide, truth_position - start, missed


def build_reference(
    design_xlsx: Path = DESIGN_XLSX, run_xlsx: Path = RUN_XLSX
) -> tuple[list[dict[str, str]], dict[tuple[str, str], TruthMapping], list[dict[str, str]]]:
    design_rows: list[dict[str, str]] = []
    peptide_accumulator: dict[tuple[str, str], dict[str, set]] = defaultdict(
        lambda: {"constructs": set(), "sites": set(), "missed": set()}
    )
    for source in read_xlsx_dicts(design_xlsx, "iSPI Amino Acid Sequence"):
        construct = str(int(float(source["ID"])))
        subpool = str(int(float(source["Subpool ID"])))
        marked = source["Phosphosite Amino Acid Sequence (s=phosphoserine)"].strip()
        truth_position = int(float(source["Position"]))
        lowercase_sites = [index for index, residue in enumerate(marked, 1) if residue == "s"]
        if lowercase_sites != [truth_position]:
            raise ValueError(
                f"construct {construct}: lowercase phosphoserine and Position disagree"
            )
        sequence = marked.upper()
        if sequence[truth_position - 1] != "S":
            raise ValueError(f"construct {construct}: truth is not serine")
        design_rows.append(
            {
                "construct_id": construct,
                "accession": f"sp|OLS{construct}|OLS",
                "subpool": subpool,
                "design_sequence": marked,
                "unmodified_sequence": sequence,
                "truth_construct_position": truth_position,
                "truth_residue": "S",
                "source": str(design_xlsx.resolve()),
            }
        )
        for peptide, local_site, missed in tryptic_peptides(sequence, truth_position):
            item = peptide_accumulator[(subpool, peptide)]
            item["constructs"].add(construct)
            item["sites"].add(local_site)
            item["missed"].add(missed)

    truth_map: dict[tuple[str, str], TruthMapping] = {}
    for key, item in peptide_accumulator.items():
        sites = tuple(sorted(item["sites"]))
        status = "unique_truth" if len(sites) == 1 else "positional_isomer_ambiguous"
        if len(sites) == 1 and len(item["constructs"]) > 1:
            status = "multiple_constructs_same_truth"
        truth_map[key] = TruthMapping(
            construct_ids=tuple(sorted(item["constructs"], key=int)),
            truth_sites=sites,
            missed_cleavages=tuple(sorted(item["missed"])),
            status=status,
        )

    run_rows = []
    for source in read_xlsx_dicts(run_xlsx, "Sheet1"):
        run_id = source["Raw File"].strip()
        if not run_id.startswith("ea") or source["Resolution"].strip() != "hrMS2":
            continue
        run_rows.append(
            {
                "run_id": run_id,
                "raw_file": f"{run_id}.raw",
                "instrument": source["Instrument"].strip(),
                "resolution": source["Resolution"].strip(),
                "subpool": str(int(float(source["Subpool"]))),
                "label": source["Label"].strip(),
                "collision": source["Collision"].strip(),
                "faims_cv": source["FAIMS CV"].strip(),
                "main_six_tool_cohort": str(run_id in MAIN_RUNS),
            }
        )
    return design_rows, truth_map, sorted(run_rows, key=lambda row: row["run_id"])


def truth_peptide_rows(truth_map: dict[tuple[str, str], TruthMapping]):
    for (subpool, peptide), mapping in sorted(truth_map.items()):
        yield {
            "subpool": subpool,
            "peptide_sequence": peptide,
            "construct_ids": ";".join(mapping.construct_ids),
            "truth_peptide_sites": ";".join(map(str, mapping.truth_sites)),
            "missed_cleavages": ";".join(map(str, mapping.missed_cleavages)),
            "mapping_status": mapping.status,
        }


def modification_record(element: ET.Element) -> dict[str, str]:
    cv = next((child for child in element if local_name(child.tag) == "cvParam"), None)
    return {
        "location": element.attrib.get("location", ""),
        "residue": element.attrib.get("residues", ""),
        "mass_delta": element.attrib.get("monoisotopicMassDelta", ""),
        "accession": "" if cv is None else cv.attrib.get("accession", ""),
        "name": "" if cv is None else cv.attrib.get("name", ""),
    }


def encode_modified_sequence(sequence: str, modifications: list[dict[str, str]]) -> str:
    by_site: dict[int, list[str]] = defaultdict(list)
    for modification in modifications:
        token = SUPPORTED_MODS.get(modification["accession"])
        if token:
            by_site[int(modification["location"])].append(token)
    output = ["_"]
    for position, residue in enumerate(sequence, 1):
        output.append(residue)
        for token in sorted(by_site.get(position, ())):
            output.append(f"({token})")
    output.append("_")
    return "".join(output)


def cv_values(element: ET.Element) -> dict[str, str]:
    result = {}
    for child in element:
        if local_name(child.tag) != "cvParam":
            continue
        name = child.attrib.get("name", "")
        result[name] = child.attrib.get("value", "")
        accession = child.attrib.get("accession", "")
        if accession:
            result[accession] = child.attrib.get("value", "")
    return result


def clean_accession(accession: str) -> str:
    return accession.removeprefix("##")


def accession_construct_id(accession: str) -> str | None:
    match = OLS_RE.search(clean_accession(accession))
    return match.group(1) if match else None


def parse_mzidentml(path: Path, run: dict[str, str]):
    db_sequences: dict[str, str] = {}
    peptides: dict[str, tuple[str, list[dict[str, str]]]] = {}
    evidences: dict[str, tuple[str, bool]] = {}
    run_id = run["run_id"]
    raw_file = run["raw_file"]
    for _, element in ET.iterparse(path, events=("end",)):
        tag = local_name(element.tag)
        if tag == "DBSequence":
            db_sequences[element.attrib["id"]] = element.attrib.get("accession", "")
            element.clear()
        elif tag == "Peptide":
            sequence = ""
            modifications = []
            for child in element:
                child_tag = local_name(child.tag)
                if child_tag == "PeptideSequence":
                    sequence = (child.text or "").strip()
                elif child_tag == "Modification":
                    modifications.append(modification_record(child))
            peptides[element.attrib["id"]] = (sequence, modifications)
            element.clear()
        elif tag == "PeptideEvidence":
            evidences[element.attrib["id"]] = (
                db_sequences.get(element.attrib.get("dBSequence_ref", ""), ""),
                element.attrib.get("isDecoy", "false").lower() == "true",
            )
            element.clear()
        elif tag == "SpectrumIdentificationResult":
            spectrum_id_text = element.attrib.get("spectrumID", "")
            scan_match = SCAN_RE.search(spectrum_id_text)
            if scan_match is None:
                element.clear()
                continue
            scan = int(scan_match.group(1))
            spectrum_id = f"PXD031171:{raw_file}:scan={scan}"
            for item in element:
                if local_name(item.tag) != "SpectrumIdentificationItem":
                    continue
                rank = int(item.attrib.get("rank", "0"))
                passed = item.attrib.get("passThreshold", "false").lower() == "true"
                if rank != 1 or not passed:
                    continue
                peptide_ref = item.attrib.get("peptide_ref", "")
                sequence, modifications = peptides[peptide_ref]
                evidence_refs = [
                    child.attrib.get("peptideEvidence_ref", "")
                    for child in item
                    if local_name(child.tag) == "PeptideEvidenceRef"
                ]
                evidence_rows = [evidences[ref] for ref in evidence_refs if ref in evidences]
                accessions = tuple(sorted({clean_accession(row[0]) for row in evidence_rows}))
                decoy_flags = {row[1] for row in evidence_rows}
                if decoy_flags == {True}:
                    target_decoy = "decoy"
                elif decoy_flags == {False}:
                    target_decoy = "target"
                else:
                    target_decoy = "mixed"
                phospho_sites = tuple(
                    sorted(
                        int(mod["location"])
                        for mod in modifications
                        if mod["accession"] == "UNIMOD:21"
                    )
                )
                oxidation_sites = tuple(
                    sorted(
                        int(mod["location"])
                        for mod in modifications
                        if mod["accession"] == "UNIMOD:35"
                    )
                )
                unsupported = [
                    mod for mod in modifications if mod["accession"] not in SUPPORTED_MODS
                ]
                values = cv_values(item)
                psm_id = f"{spectrum_id}:published_sii={item.attrib.get('id', '')}"
                yield {
                    "psm_id": psm_id,
                    "spectrum_id": spectrum_id,
                    "run_id": run_id,
                    "raw_file": raw_file,
                    "scan_number": scan,
                    "rank": rank,
                    "pass_threshold": passed,
                    "target_decoy": target_decoy,
                    "sequence": sequence,
                    "modified_sequence": encode_modified_sequence(sequence, modifications),
                    "charge": int(item.attrib.get("chargeState", "0")),
                    "precursor_mz": item.attrib.get("experimentalMassToCharge", ""),
                    "calculated_mz": item.attrib.get("calculatedMassToCharge", ""),
                    "phospho_count": len(phospho_sites),
                    "oxidation_sites": ";".join(map(str, oxidation_sites)),
                    "engine_phosphosites": ";".join(map(str, phospho_sites)),
                    "unsupported_modifications": json.dumps(
                        unsupported, separators=(",", ":")
                    ),
                    "protein_accessions": ";".join(accessions),
                    "protein_construct_ids": tuple(
                        sorted(
                            {
                                construct
                                for accession in accessions
                                if (construct := accession_construct_id(accession))
                            },
                            key=int,
                        )
                    ),
                    "matched_peaks": values.get("number of matched peaks", ""),
                    "xcorr": values.get("SEQUEST:xcorr", ""),
                    "deltacn": values.get("SEQUEST:deltacn", ""),
                    "spscore": values.get("SEQUEST:spscore", ""),
                    "sprank": values.get("SEQUEST:sprank", ""),
                    "subpool": run["subpool"],
                    "label": run["label"],
                    "collision": run["collision"],
                    "main_cohort": run_id in MAIN_RUNS,
                }
            element.clear()


def exclusion_reasons(
    row: dict, truth: TruthMapping | None, max_charge: int = 6
) -> list[str]:
    reasons = []
    if not row["main_cohort"]:
        reasons.append("not_lf_hcd_main_cohort")
    if row["target_decoy"] != "target":
        reasons.append(f"{row['target_decoy']}_identification")
    if not row["protein_construct_ids"]:
        reasons.append("not_ols_synthetic_target")
    if truth is None:
        reasons.append("peptide_absent_from_subpool_truth_map")
    elif truth.status == "positional_isomer_ambiguous":
        reasons.append("positional_isomer_ambiguous")
    if row["phospho_count"] != 1:
        reasons.append("not_singly_phosphorylated")
    if row["unsupported_modifications"] != "[]":
        reasons.append("unsupported_variable_modification")
    if not 7 <= len(row["sequence"]) <= 30:
        reasons.append("peptide_length_outside_7_30")
    if not 2 <= int(row["charge"]) <= max_charge:
        reasons.append(f"charge_outside_2_{max_charge}")
    if sum(residue in "STY" for residue in row["sequence"]) < 2:
        reasons.append("fewer_than_two_candidate_sty_sites")
    if truth is not None and truth.truth_sites:
        site = truth.truth_sites[0]
        if row["sequence"][site - 1] != "S":
            reasons.append("truth_residue_not_serine")
    return reasons


def assign_splits(benchmark_rows: list[dict]) -> list[dict[str, str]]:
    union_find = UnionFind()
    sequence_constructs: dict[str, set[str]] = defaultdict(set)
    for row in benchmark_rows:
        constructs = set(row["truth_construct_ids"].split(";"))
        constructs.discard("")
        sequence_constructs[row["sequence"]].update(constructs)
        ordered = sorted(constructs, key=int)
        for construct in ordered:
            union_find.find(construct)
        for left, right in zip(ordered, ordered[1:]):
            union_find.union(left, right)
    for constructs in sequence_constructs.values():
        ordered = sorted(constructs, key=int)
        for left, right in zip(ordered, ordered[1:]):
            union_find.union(left, right)

    component_members: dict[str, set[str]] = defaultdict(set)
    for construct in union_find.parent:
        component_members[union_find.find(construct)].add(construct)
    component_ids = {
        root: ";".join(sorted(members, key=int))
        for root, members in component_members.items()
    }
    component_split = {}
    for root, component_id in component_ids.items():
        bucket = int(hashlib.sha256(component_id.encode()).hexdigest()[:8], 16) % 100
        component_split[root] = (
            "train" if bucket < 75 else "validation" if bucket < 90 else "holdout"
        )

    split_rows = []
    for row in benchmark_rows:
        constructs = [value for value in row["truth_construct_ids"].split(";") if value]
        root = union_find.find(constructs[0])
        row["split"] = component_split[root]
        split_rows.append(
            {
                "psm_id": row["psm_id"],
                "spectrum_id": row["spectrum_id"],
                "sequence": row["sequence"],
                "truth_construct_ids": row["truth_construct_ids"],
                "component_id": component_ids[root],
                "split": row["split"],
            }
        )
    return split_rows


def validate_splits(rows: list[dict[str, str]]) -> None:
    for key in ("sequence", "component_id"):
        groups: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            groups[row[key]].add(row["split"])
        leaked = [value for value, splits in groups.items() if len(splits) > 1]
        if leaked:
            raise ValueError(f"split leakage by {key}: {leaked[:5]}")


def process_identifications(
    truth_map: dict[tuple[str, str], TruthMapping],
    run_rows: list[dict[str, str]],
    raw_root: Path = RAW_ROOT,
    output_root: Path = OUTPUT_ROOT,
) -> dict:
    identification_rows = []
    benchmark_rows = []
    evaluation_rows = []
    feature_rows = []
    audit_rows = []
    reason_counts = Counter()
    main_reason_counts = Counter()
    main_first_reason_counts = Counter()
    run_counts = Counter()

    for run in run_rows:
        path = raw_root / f"{run['run_id']}.mzIdentML"
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in parse_mzidentml(path, run):
            truth = truth_map.get((run["subpool"], row["sequence"]))
            reasons = exclusion_reasons(row, truth)
            included = not reasons
            row["truth_construct_ids"] = (
                "" if truth is None else ";".join(truth.construct_ids)
            )
            row["truth_peptide_sites"] = (
                "" if truth is None else ";".join(map(str, truth.truth_sites))
            )
            row["truth_mapping_status"] = "unmapped" if truth is None else truth.status
            row["benchmark_eligible"] = included
            row["exclusion_reason"] = "" if included else reasons[0]
            identification_rows.append(row)
            run_counts[(run["run_id"], "published_rank1_pass")] += 1
            if included:
                run_counts[(run["run_id"], "benchmark")] += 1
            for reason in reasons or ["included"]:
                reason_counts[reason] += 1
            if row["main_cohort"]:
                main_first_reason_counts[reasons[0] if reasons else "included"] += 1
                for reason in reasons or ["included"]:
                    main_reason_counts[reason] += 1
            audit_rows.append(
                {
                    "psm_id": row["psm_id"],
                    "run_id": run["run_id"],
                    "spectrum_id": row["spectrum_id"],
                    "target_decoy": row["target_decoy"],
                    "sequence": row["sequence"],
                    "included": included,
                    "first_exclusion_reason": "" if included else reasons[0],
                    "all_exclusion_reasons": ";".join(reasons),
                }
            )
            if row["main_cohort"]:
                experimental = float(row["precursor_mz"])
                calculated = float(row["calculated_mz"])
                feature_rows.append(
                    {
                        **row,
                        "mass_error_da": experimental - calculated,
                    }
                )
            if not included:
                continue
            assert truth is not None and len(truth.truth_sites) == 1
            truth_site = truth.truth_sites[0]
            candidate_sites = tuple(
                position
                for position, residue in enumerate(row["sequence"], 1)
                if residue in "STY"
            )
            engine_sites = tuple(
                int(value) for value in row["engine_phosphosites"].split(";") if value
            )
            benchmark = {
                **row,
                "candidate_STY_sites": ";".join(map(str, candidate_sites)),
                "candidate_STY_count": len(candidate_sites),
                "candidate_combination_count": math.comb(
                    len(candidate_sites), row["phospho_count"]
                ),
                "fragmentation": "HCD",
                "retention_time": "",
                "search_score": row["xcorr"],
                "pep": "",
                "psm_qvalue": "",
                "identification_branch": "published_run_level_1pct_fdr",
                "localization_disagreement": str(engine_sites != (truth_site,)),
                "ground_truth_site": truth_site,
                "ground_truth_residue": "S",
                "split": "",
            }
            benchmark_rows.append(benchmark)
            evaluation_rows.append(
                {
                    "psm_id": row["psm_id"],
                    "spectrum_id": row["spectrum_id"],
                    "raw_file": row["raw_file"],
                    "scan_number": row["scan_number"],
                    "sequence": row["sequence"],
                    "truth_construct_ids": benchmark["truth_construct_ids"],
                    "ground_truth_site": truth_site,
                    "ground_truth_residue": "S",
                    "truth_mapping_status": benchmark["truth_mapping_status"],
                    "engine_phosphosites": row["engine_phosphosites"],
                    "engine_localization_correct": engine_sites == (truth_site,),
                    "split": "",
                }
            )

    split_rows = assign_splits(benchmark_rows)
    validate_splits(split_rows)
    split_by_psm = {row["psm_id"]: row["split"] for row in split_rows}
    for row in evaluation_rows:
        row["split"] = split_by_psm[row["psm_id"]]

    write_tsv(
        output_root / "identifications/published_comet_lda_psm.tsv",
        identification_rows,
        IDENTIFICATION_FIELDS,
    )
    write_tsv(
        output_root / "benchmark/main_six_tool_benchmark.tsv",
        benchmark_rows,
        BENCHMARK_FIELDS,
    )
    write_tsv(
        output_root / "benchmark/evaluation_truth.tsv",
        evaluation_rows,
        EVALUATION_FIELDS,
    )
    write_tsv(output_root / "splits/split_manifest.tsv", split_rows, SPLIT_FIELDS)
    write_tsv(output_root / "qc/filtering_audit.tsv", audit_rows, FILTER_AUDIT_FIELDS)
    write_tsv(output_root / "features/engine_psm.tsv", feature_rows, FEATURE_FIELDS)

    funnel_rows = [
        {"scope": "all_runs", "stage": "published_rank1_pass", "count": len(identification_rows)},
        {"scope": "main_cohort", "stage": "published_rank1_pass", "count": sum(row["main_cohort"] for row in identification_rows)},
        {"scope": "main_cohort", "stage": "six_tool_benchmark", "count": len(benchmark_rows)},
    ]
    funnel_rows.extend(
        {"scope": "exclusion_reason", "stage": reason, "count": count}
        for reason, count in sorted(reason_counts.items())
    )
    funnel_rows.extend(
        {"scope": "main_first_outcome", "stage": reason, "count": count}
        for reason, count in sorted(main_first_reason_counts.items())
    )
    funnel_rows.extend(
        {"scope": "main_all_reasons", "stage": reason, "count": count}
        for reason, count in sorted(main_reason_counts.items())
    )
    funnel_rows.extend(
        {"scope": run_id, "stage": stage, "count": count}
        for (run_id, stage), count in sorted(run_counts.items())
    )
    write_tsv(output_root / "qc/filtering_funnel.tsv", funnel_rows, ["scope", "stage", "count"])

    summary = {
        "identification_basis": "published mzIdentML rank-1 passThreshold=true; authors report per-run 1% PSM FDR",
        "psm_qvalue_available": False,
        "main_runs": list(MAIN_RUNS),
        "counts": {
            "published_rank1_pass_all_runs": len(identification_rows),
            "published_rank1_pass_main_runs": sum(row["main_cohort"] for row in identification_rows),
            "main_six_tool_benchmark": len(benchmark_rows),
            "engine_feature_rows_main_runs": len(feature_rows),
        },
        "split_counts": dict(Counter(row["split"] for row in split_rows)),
        "engine_localization_correct": sum(
            str(row["engine_localization_correct"]).lower() == "true"
            for row in evaluation_rows
        ),
        "truth_scope": "single designed phosphoserine only; no pT/pY ground truth",
        "prosit_collision_energy_assumption": 0.40,
    }
    (output_root / "qc").mkdir(parents=True, exist_ok=True)
    (output_root / "qc/preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def write_reference_outputs(
    design_rows: list[dict[str, str]],
    truth_map: dict[tuple[str, str], TruthMapping],
    run_rows: list[dict[str, str]],
    output_root: Path = OUTPUT_ROOT,
) -> None:
    write_tsv(
        output_root / "reference/ispi_design_reference.tsv", design_rows, DESIGN_FIELDS
    )
    write_tsv(
        output_root / "reference/truth_peptide_reference.tsv",
        truth_peptide_rows(truth_map),
        TRUTH_PEPTIDE_FIELDS,
    )
    write_tsv(output_root / "reference/run_metadata.tsv", run_rows, RUN_FIELDS)


def parse_mgf_index(path: Path, raw_file: str):
    current = None
    peak_count = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "BEGIN IONS":
                current = {}
                peak_count = 0
            elif line == "END IONS" and current is not None:
                scan_value = current.get("SCANS", "")
                if scan_value.isdigit():
                    scan = int(scan_value)
                    yield {
                        "spectrum_id": f"PXD031171:{raw_file}:scan={scan}",
                        "raw_file": raw_file,
                        "scan_number": scan,
                        "title": current.get("TITLE", ""),
                        "rt_seconds": current.get("RTINSECONDS", ""),
                        "precursor_mz": current.get("PEPMASS", "").split()[0],
                        "precursor_charge": current.get("CHARGE", "").rstrip("+"),
                        "peak_count": peak_count,
                        "source_mgf": str(path.resolve()),
                    }
                current = None
            elif current is not None and "=" in line:
                key, value = line.split("=", 1)
                current[key] = value
            elif current is not None and line and line[0].isdigit():
                peak_count += 1


def parse_metadata(path: Path) -> dict[str, str]:
    values = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def build_spectrum_assets(
    run_rows: list[dict[str, str]],
    raw_root: Path = RAW_ROOT,
    output_root: Path = OUTPUT_ROOT,
) -> dict:
    spectrum_rows = []
    asset_rows = []
    for run in run_rows:
        if run["run_id"] not in MAIN_RUNS:
            continue
        run_id = run["run_id"]
        raw_file = run["raw_file"]
        raw_path = raw_root / raw_file
        spectra_dir = output_root / "spectra" / run_id
        mgf_path = spectra_dir / f"{run_id}.mgf"
        mzml_path = spectra_dir / f"{run_id}.mzML"
        indexed_path = spectra_dir / f"{run_id}.indexed.mzML"
        metadata_path = spectra_dir / f"{run_id}-metadata.txt"
        metadata = parse_metadata(metadata_path)
        if mgf_path.is_file() and mgf_path.stat().st_size:
            spectrum_rows.extend(parse_mgf_index(mgf_path, raw_file))
        asset_rows.append(
            {
                "raw_file": raw_file,
                "run_id": run_id,
                "raw_path": str(raw_path.resolve()),
                "raw_available": raw_path.is_file() and raw_path.stat().st_size > 0,
                "mgf_path": str(mgf_path.resolve()),
                "mgf_available": mgf_path.is_file() and mgf_path.stat().st_size > 0,
                "mzml_path": str(mzml_path.resolve()),
                "mzml_available": mzml_path.is_file() and mzml_path.stat().st_size > 0,
                "indexed_mzml_path": str(indexed_path.resolve()),
                "indexed_mzml_available": indexed_path.is_file()
                and indexed_path.stat().st_size > 0,
                "metadata_path": str(metadata_path.resolve()),
                "metadata_available": metadata_path.is_file()
                and metadata_path.stat().st_size > 0,
                "fragmentation_method": metadata.get("Fragmentation types", "HCD"),
                "acquisition_method": metadata.get(
                    "Device acquisition method", "published LF HCD hrMS2"
                ),
                "normalized_collision_energy": "0.40",
                "collision_energy_source": "Prosit-PTM compatibility assumption; not measured run metadata",
            }
        )
    if len({row["spectrum_id"] for row in spectrum_rows}) != len(spectrum_rows):
        raise ValueError("duplicate spectrum IDs in PXD031171 MGF assets")
    write_tsv(output_root / "data/spectrum_index.tsv", spectrum_rows, SPECTRUM_INDEX_FIELDS)
    write_tsv(output_root / "data/run_assets.tsv", asset_rows, ASSET_FIELDS)
    summary = {
        "runs": len(asset_rows),
        "spectra": len(spectrum_rows),
        "raw_available": sum(str(row["raw_available"]).lower() == "true" for row in asset_rows),
        "mgf_available": sum(str(row["mgf_available"]).lower() == "true" for row in asset_rows),
        "mzml_available": sum(str(row["mzml_available"]).lower() == "true" for row in asset_rows),
        "indexed_mzml_available": sum(
            str(row["indexed_mzml_available"]).lower() == "true" for row in asset_rows
        ),
    }
    (output_root / "qc").mkdir(parents=True, exist_ok=True)
    (output_root / "qc/spectrum_asset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("reference", "identifications", "assets", "all"),
        nargs="?",
        default="all",
    )
    parser.add_argument("--design-xlsx", type=Path, default=DESIGN_XLSX)
    parser.add_argument("--run-xlsx", type=Path, default=RUN_XLSX)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    design_rows, truth_map, run_rows = build_reference(args.design_xlsx, args.run_xlsx)
    if args.stage in {"reference", "all"}:
        write_reference_outputs(design_rows, truth_map, run_rows, args.output_root)
    summary = {
        "design_constructs": len(design_rows),
        "truth_peptides": len(truth_map),
        "runs": len(run_rows),
    }
    if args.stage in {"identifications", "all"}:
        summary.update(
            process_identifications(truth_map, run_rows, args.raw_root, args.output_root)
        )
    if args.stage in {"assets", "all"}:
        summary["spectrum_assets"] = build_spectrum_assets(
            run_rows, args.raw_root, args.output_root
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
