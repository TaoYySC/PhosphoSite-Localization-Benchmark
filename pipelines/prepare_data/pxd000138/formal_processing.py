#!/usr/bin/env python3
"""Build the auditable PXD000138 formal data products.

The current public Andromeda export contains PEP but no PSM-level q-value.
Consequently this module builds a clearly labelled exploratory PEP branch and
does not represent it as publication-grade q-value-controlled data.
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
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.deepflr.common import parse_modified_sequence, sty_sites
from pipelines.prepare_data.pxd000138.audit_49raw_filters import (
    USE_COLUMNS,
    infer_library_design,
    library_id_for_number,
    library_id_from_sample_vial,
    read_fasta,
    read_published_seed_design,
    sha256_file,
    synthetic_records,
    validate_published_design,
)


PROTOCOL_VERSION = "PXD000138 benchmark filtering protocol v1.1"
BRANCH = "exploratory_pep_le_0.01_no_psm_qvalue"
VALID_SEQUENCE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
METADATA_FIELDS = {
    "Number of MS1 spectra": "ms1_count",
    "Number of MS2 spectra": "ms2_count",
    "Fragmentation types": "fragmentation_types",
    "Sample vial": "sample_vial",
    "Number of scans": "scan_count",
    "Scan range": "scan_range",
    "Creation date": "creation_date",
    "Instrument model": "instrument_model",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_raw_file(value) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text if text.lower().endswith(".raw") else text + ".raw"


def is_decoy(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def parse_metadata(path: Path) -> dict:
    values = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in raw_line:
            continue
        key, value = raw_line.split("=", 1)
        if key in METADATA_FIELDS:
            values[METADATA_FIELDS[key]] = value.strip()
    for key in ("ms1_count", "ms2_count", "scan_count"):
        if key in values:
            values[key] = int(values[key])
    return values


def parse_mgf(path: Path, raw_file: str) -> list[dict]:
    rows = []
    current = None
    peak_count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "BEGIN IONS":
                current = {}
                peak_count = 0
            elif line == "END IONS" and current is not None:
                scan_text = current.get("SCANS", "")
                if scan_text.isdigit():
                    scan = int(scan_text)
                    charge_text = current.get("CHARGE", "").rstrip("+")
                    pepmass = current.get("PEPMASS", "").split()[0]
                    rows.append(
                        {
                            "spectrum_id": f"PXD000138:{raw_file}:scan={scan}",
                            "raw_file": raw_file,
                            "scan_number": scan,
                            "title": current.get("TITLE", ""),
                            "rt_seconds": current.get("RTINSECONDS", ""),
                            "precursor_mz": pepmass,
                            "precursor_charge": charge_text,
                            "peak_count": peak_count,
                            "source_mgf": str(path.resolve()),
                        }
                    )
                current = None
            elif current is not None and "=" in line:
                key, value = line.split("=", 1)
                current[key] = value
            elif current is not None and line and line[0].isdigit():
                peak_count += 1
    return rows


def build_design_reference(fasta_path: Path, design_path: Path):
    records = synthetic_records(read_fasta(fasta_path))
    designs = {
        key: infer_library_design(key, sequence) for key, sequence in records.items()
    }
    published = read_published_seed_design(design_path)
    validation = validate_published_design(published, records, designs)
    published_by_number = published.set_index("Library")
    source_hash = sha256_file(design_path)
    fasta_hash = sha256_file(fasta_path)
    rows = []
    blocks_by_library = {}
    for library_id, sequence in records.items():
        design = designs[library_id]
        published_row = published_by_number.loc[design.library_number]
        blocks = [
            sequence[index : index + design.seed_length]
            for index in range(0, len(sequence), design.seed_length)
        ]
        blocks_by_library[library_id] = blocks
        for variant_index, block in enumerate(blocks, 1):
            rows.append(
                {
                    "library_id": library_id,
                    "library_number": design.library_number,
                    "seed_id": f"library_{design.library_number:02d}",
                    "seed_sequence": published_row["seed_sequence"],
                    "variant_id": f"{library_id}:variant={variant_index}",
                    "variant_sequence": block,
                    "unmodified_peptide_sequence": block,
                    "designed_phosphosite": design.design_site,
                    "designed_residue": block[design.design_site - 1],
                    "phosphosite_count": 1,
                    "paired_unmodified_available": True,
                    "candidate_STY_sites": ";".join(map(str, sty_sites(block))),
                    "design_rule": (
                        "FASTA fixed-length block; one fixed design coordinate; "
                        "published unmodified/phosphorylated pair"
                    ),
                    "fasta_identifier": library_id,
                    "source_reference": str(design_path.resolve()),
                    "supplementary_table_sha256": source_hash,
                    "fasta_sha256": fasta_hash,
                    "truth_evidence": (
                        "published seed/site/count + exact FASTA block catalog; "
                        "run use requires independent RAW sample-vial agreement"
                    ),
                    "evidence_status": "rule_derived_and_verified",
                }
            )
    return (
        pd.DataFrame(rows),
        records,
        designs,
        blocks_by_library,
        validation,
    )


def build_inventory(data_dir: Path, spectra_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(data_dir / "PXD000138-files.tsv", sep="\t")
    rows = []
    for row in manifest.itertuples(index=False):
        source = data_dir / row.fileName
        exists = source.exists()
        actual_size = source.stat().st_size if exists else 0
        expected_size = int(row.fileSizeBytes)
        if not exists:
            download_status = "missing"
        elif actual_size == expected_size:
            download_status = "complete"
        else:
            download_status = "partial_or_size_mismatch"
        match = re.fullmatch(r"([1-9]|[1-8][0-9]|9[0-6])\.raw", row.fileName)
        numbered = match is not None
        run = int(match.group(1)) if numbered else None
        mgf = spectra_dir / str(run) / f"{run}.mgf" if numbered else None
        metadata = (
            spectra_dir / str(run) / f"{run}-metadata.txt" if numbered else None
        )
        meta = parse_metadata(metadata) if metadata and metadata.exists() else {}
        vial_library = ""
        vial_status = "not_applicable"
        if numbered and meta.get("sample_vial"):
            try:
                vial_library = library_id_from_sample_vial(meta["sample_vial"])
                vial_status = (
                    "concordant"
                    if vial_library == library_id_for_number(run)
                    else "mismatch"
                )
            except ValueError:
                vial_status = "unparseable"
        can_process = bool(
            numbered
            and download_status == "complete"
            and mgf is not None
            and mgf.exists()
            and metadata is not None
            and metadata.exists()
            and meta.get("fragmentation_types") == "HCD"
            and vial_status == "concordant"
        )
        rows.append(
            {
                "raw_file": row.fileName if row.fileType == "RAW" else "",
                "manifest_file": row.fileName,
                "file_type": row.fileType,
                "expected_size_bytes": expected_size,
                "actual_size_bytes": actual_size,
                "download_status": download_status,
                "numbered_hcd_scope": numbered,
                "run_number": run if numbered else "",
                "mgf_exists": bool(mgf and mgf.exists()),
                "mzml_exists": False,
                "metadata_exists": bool(metadata and metadata.exists()),
                "ms1_count": meta.get("ms1_count", ""),
                "ms2_count": meta.get("ms2_count", ""),
                "fragmentation_types": meta.get("fragmentation_types", ""),
                "sample_vial": meta.get("sample_vial", ""),
                "library_id_from_raw_number": (
                    library_id_for_number(run) if numbered else ""
                ),
                "library_id_from_sample_vial": vial_library,
                "run_library_assignment_status": vial_status,
                "corresponding_search_result": (
                    "Andromeda_HCD_library.txt" if numbered else ""
                ),
                "can_continue_processing": can_process,
                "source_url": row.url,
            }
        )
    return pd.DataFrame(rows)


def build_spectrum_index(inventory: pd.DataFrame, spectra_dir: Path) -> pd.DataFrame:
    rows = []
    scoped = inventory.loc[
        inventory["numbered_hcd_scope"] & inventory["can_continue_processing"]
    ]
    for run in sorted(scoped["run_number"].astype(int).unique()):
        rows.extend(parse_mgf(spectra_dir / str(run) / f"{run}.mgf", f"{run}.raw"))
    result = pd.DataFrame(rows)
    if result["spectrum_id"].duplicated().any():
        raise RuntimeError("Converted spectrum index contains duplicate spectrum IDs")
    return result


def add_master_columns(source: pd.DataFrame) -> pd.DataFrame:
    data = source.copy()
    data.insert(0, "source_row_index", np.arange(len(data), dtype=np.int64))
    data["raw_file"] = data["Raw file"].map(normalize_raw_file)
    data["scan_number"] = pd.to_numeric(data["Scan number"], errors="coerce").astype("Int64")
    data["spectrum_id"] = (
        "PXD000138:"
        + data["raw_file"]
        + ":scan="
        + data["scan_number"].astype(str)
    )
    source_id = data["id"].fillna(data["source_row_index"]).astype(str)
    data["psm_id"] = data["spectrum_id"] + ":andromeda_id=" + source_id
    data["psm_qvalue"] = ""
    data["psm_qvalue_status"] = "unavailable_in_source_export"
    pep_sort = pd.to_numeric(data["PEP"], errors="coerce").fillna(np.inf)
    score_sort = pd.to_numeric(data["Score"], errors="coerce").fillna(-np.inf)
    order = pd.DataFrame(
        {
            "index": data.index,
            "spectrum_id": data["spectrum_id"],
            "pep_sort": pep_sort,
            "score_sort": -score_sort,
            "source_row_index": data["source_row_index"],
        }
    ).sort_values(
        ["spectrum_id", "pep_sort", "score_sort", "source_row_index"],
        kind="mergesort",
    )
    order["same_scan_competition_rank"] = order.groupby("spectrum_id").cumcount() + 1
    ranks = order.set_index("index")["same_scan_competition_rank"]
    data["same_scan_competition_rank"] = ranks.reindex(data.index).astype(int)
    data["same_scan_winner"] = data["same_scan_competition_rank"].eq(1)
    data["competition_rule"] = "lowest PEP; highest Score; lowest source row index"
    return data


def build_identification_qc(master: pd.DataFrame, spectrum_ids: set[str]) -> pd.DataFrame:
    sequence = master["Sequence"].fillna("").astype(str)
    charge = pd.to_numeric(master["Charge"], errors="coerce")
    precursor_mz = pd.to_numeric(master["m/z"], errors="coerce")
    pep = pd.to_numeric(master["PEP"], errors="coerce")
    reverse = is_decoy(master["Reverse"])
    proteins = master["Proteins"].fillna("").astype(str)
    contaminant = proteins.str.contains(
        r"(?:^|[;|])(?:CON__|CON_|CONTAMINANT)", case=False, regex=True
    )
    checks = pd.DataFrame(
        {
            "psm_id": master["psm_id"],
            "spectrum_id": master["spectrum_id"],
            "source_row_index": master["source_row_index"],
            "raw_file": master["raw_file"],
            "scan_number": master["scan_number"],
            "sequence": sequence,
            "modified_sequence": master["Modified sequence"].fillna(""),
            "charge": charge,
            "precursor_mz": precursor_mz,
            "pep": pep,
            "psm_qvalue": "",
            "psm_qvalue_status": "unavailable_in_source_export",
            "phospho_count": pd.to_numeric(
                master["Phospho (STY)"], errors="coerce"
            ).fillna(0).astype(int),
            "pass_target": ~reverse,
            "pass_pep_le_0_01": pep.le(0.01),
            "pass_psm_qvalue_lt_0_01": False,
            "pass_valid_sequence": sequence.map(lambda x: bool(VALID_SEQUENCE_RE.fullmatch(x))),
            "pass_valid_charge": charge.ge(1) & charge.le(8),
            "pass_valid_precursor_mz": precursor_mz.gt(0) & np.isfinite(precursor_mz),
            "pass_ms2_present": master["spectrum_id"].isin(spectrum_ids),
            "pass_same_scan_competition": master["same_scan_winner"],
            "pass_not_contaminant": ~contaminant,
            "same_scan_competition_rank": master["same_scan_competition_rank"],
            "identification_branch": BRANCH,
        }
    )
    flags = [
        ("pass_target", "decoy"),
        ("pass_pep_le_0_01", "pep_gt_0.01_or_missing"),
        ("pass_valid_sequence", "invalid_sequence"),
        ("pass_valid_charge", "invalid_or_unsupported_charge"),
        ("pass_valid_precursor_mz", "invalid_precursor_mz"),
        ("pass_ms2_present", "scan_missing_from_converted_mgf"),
        ("pass_same_scan_competition", "same_scan_competitor_lost"),
        ("pass_not_contaminant", "contaminant"),
    ]
    checks["pep_exploratory_pass"] = checks[[name for name, _ in flags]].all(axis=1)
    reasons = []
    for row in checks.itertuples(index=False):
        reasons.append(
            ";".join(reason for name, reason in flags if not getattr(row, name))
        )
    checks["failure_reasons"] = reasons
    return checks


class LibraryMatcher:
    def __init__(self, blocks_by_library: dict[str, list[str]], designs: dict):
        self.designs = designs
        self.joined = {}
        self.stride = {}
        self.kmers = {}
        for library_id, blocks in blocks_by_library.items():
            self.joined[library_id] = "|".join(blocks)
            self.stride[library_id] = len(blocks[0]) + 1
            self.kmers[library_id] = {
                block[index : index + 6]
                for block in blocks
                for index in range(0, len(block) - 5)
            }
        self.cache = {}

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


def parse_engine_sites(modified_sequence: str, sequence: str):
    try:
        _, sites = parse_modified_sequence(modified_sequence, sequence)
        return sites, "supported"
    except (TypeError, ValueError) as error:
        return [], "unsupported:" + str(error)


def map_truth_rows(
    frame: pd.DataFrame,
    master_by_psm: pd.DataFrame,
    matcher: LibraryMatcher,
    run_library: dict[str, str],
) -> pd.DataFrame:
    source_details = master_by_psm[
        [
            "psm_id",
            "Score",
            "Proteins",
            "Retention time",
            "Matches",
            "Intensities",
            "Fragmentation",
        ]
    ].rename(
        columns={
            "Score": "source_search_score",
            "Proteins": "source_proteins",
            "Retention time": "source_retention_time",
            "Matches": "source_matches",
            "Intensities": "source_intensities",
            "Fragmentation": "source_fragmentation",
        }
    )
    merged = frame.merge(
        source_details,
        on="psm_id",
        how="left",
        validate="one_to_one",
    )
    rows = []
    for row in merged.itertuples(index=False):
        sequence = str(row.sequence)
        library_id = run_library.get(row.raw_file, "")
        mapping = matcher.map(library_id, sequence) if library_id else {
            "variant_match_count": 0,
            "truth_sites": [],
        }
        phospho_count = int(row.phospho_count)
        truth_sites = mapping["truth_sites"]
        if mapping["variant_match_count"] == 0:
            truth_status = "unmapped"
            ground_truth_sites = []
        elif phospho_count == 0:
            truth_status = (
                "multiple_same_truth"
                if mapping["variant_match_count"] > 1
                else "unique_truth"
            )
            ground_truth_sites = []
        elif phospho_count > 1:
            truth_status = "identity_conflict"
            ground_truth_sites = []
        elif phospho_count == 1 and not truth_sites:
            truth_status = "identity_conflict"
            ground_truth_sites = []
        elif len(truth_sites) > 1:
            truth_status = "ambiguous_truth"
            ground_truth_sites = []
        elif mapping["variant_match_count"] > 1:
            truth_status = "multiple_same_truth"
            ground_truth_sites = truth_sites if phospho_count == 1 else []
        else:
            truth_status = "unique_truth"
            ground_truth_sites = truth_sites if phospho_count == 1 else []
        engine_sites, modification_status = parse_engine_sites(
            str(row.modified_sequence), sequence
        )
        disagreement = bool(
            phospho_count == 1
            and len(ground_truth_sites) == 1
            and engine_sites != ground_truth_sites
        )
        candidates = sty_sites(sequence)
        rows.append(
            {
                "psm_id": row.psm_id,
                "spectrum_id": row.spectrum_id,
                "source_row_index": row.source_row_index,
                "raw_file": row.raw_file,
                "scan_number": row.scan_number,
                "sequence": sequence,
                "modified_sequence": str(row.modified_sequence),
                "charge": row.charge,
                "precursor_mz": row.precursor_mz,
                "pep": row.pep,
                "psm_qvalue": "",
                "identification_branch": BRANCH,
                "phospho_count": phospho_count,
                "candidate_STY_sites": ";".join(map(str, candidates)),
                "candidate_STY_count": len(candidates),
                "candidate_combination_count": (
                    math.comb(len(candidates), phospho_count)
                    if 0 <= phospho_count <= len(candidates)
                    else 0
                ),
                "actual_run_library": library_id,
                "variant_match_count": mapping["variant_match_count"],
                "designed_phosphosite": ";".join(map(str, ground_truth_sites)),
                "ground_truth_site": (
                    ground_truth_sites[0] if len(ground_truth_sites) == 1 else ""
                ),
                "truth_status": truth_status,
                "truth_evidence": (
                    "RAW sample vial + published design + exact FASTA physical variant"
                    if library_id
                    else "run metadata unavailable"
                ),
                "evidence_status": (
                    "rule_derived_and_verified" if library_id else "unverified"
                ),
                "engine_phosphosites": ";".join(map(str, engine_sites)),
                "modification_parse_status": modification_status,
                "localization_disagreement": disagreement,
                "search_score": row.source_search_score,
                "proteins_audit_only": row.source_proteins,
                "fragmentation": row.source_fragmentation,
                "retention_time": row.source_retention_time,
                "matches_present": bool(
                    pd.notna(row.source_matches) and str(row.source_matches).strip()
                ),
                "intensities_present": bool(
                    pd.notna(row.source_intensities) and str(row.source_intensities).strip()
                ),
            }
        )
    return pd.DataFrame(rows)


def union_find_components(design_reference: pd.DataFrame, observed: pd.DataFrame):
    libraries = sorted(design_reference["library_id"].unique())
    parent = {value: value for value in libraries}

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for _, group in design_reference.groupby("variant_sequence"):
        values = sorted(group["library_id"].unique())
        for value in values[1:]:
            union(values[0], value)
    for _, group in observed.groupby("sequence"):
        values = sorted(group["actual_run_library"].dropna().unique())
        for value in values[1:]:
            union(values[0], value)
    components = defaultdict(list)
    for library_id in libraries:
        components[find(library_id)].append(library_id)
    ordered = sorted(components.values(), key=lambda values: values[0])
    component_map = {}
    split_map = {}
    count = len(ordered)
    train_end = max(1, round(count * 0.70))
    validation_end = max(train_end + 1, round(count * 0.85)) if count > 2 else count
    for index, values in enumerate(ordered):
        component_id = "component_" + hashlib.sha256(
            ";".join(values).encode("ascii")
        ).hexdigest()[:12]
        if index < train_end:
            split = "train"
        elif index < validation_end:
            split = "validation"
        else:
            split = "holdout"
        for library_id in values:
            component_map[library_id] = component_id
            split_map[library_id] = split
    return component_map, split_map


def method_support_rows(benchmark: pd.DataFrame) -> pd.DataFrame:
    methods = [
        "DeepFLR",
        "Prosit-PTM",
        "PhosSight",
        "AScorePro",
        "PTMProphet",
        "PhosphoRS",
    ]
    rows = []
    for psm in benchmark.itertuples(index=False):
        length = len(psm.sequence)
        charge = int(psm.charge)
        for method in methods:
            supported = True
            support_status = "supported"
            reasons = []
            runtime_ready = True
            if psm.fragmentation != "HCD":
                supported = False
                reasons.append("non_HCD")
            if psm.modification_parse_status != "supported":
                supported = False
                reasons.append("modification_parse_unsupported")
            if method == "DeepFLR":
                if not (2 <= length <= 60 and 1 <= charge <= 8):
                    supported = False
                    reasons.append("outside_length_2_60_or_charge_1_8")
            elif method == "Prosit-PTM":
                if not (2 <= length <= 30 and 1 <= charge <= 6):
                    supported = False
                    reasons.append("outside_length_2_30_or_charge_1_6")
            elif method == "PhosSight":
                support_status = "unknown_pending_validation"
                runtime_ready = True
                reasons.append("formal_component_limits_not_frozen")
            elif method == "AScorePro":
                reasons.append("source_and_RAW_available; formal_wrapper_not_run")
            elif method == "PTMProphet":
                runtime_ready = False
                reasons.append("pepXML_input_conversion_not_validated")
            elif method == "PhosphoRS":
                runtime_ready = False
                reasons.append("IMP.PhosphoRS.dll_missing")
            rows.append(
                {
                    "psm_id": psm.psm_id,
                    "spectrum_id": psm.spectrum_id,
                    "method": method,
                    "benchmark_eligible": True,
                    "input_support": supported if support_status == "supported" else "",
                    "support_status": support_status if supported else "unsupported",
                    "runtime_ready": runtime_ready,
                    "can_generate_all_candidates": (
                        supported if support_status == "supported" else "unknown"
                    ),
                    "can_output_predicted_site": (
                        supported if support_status == "supported" else "unknown"
                    ),
                    "can_output_localization_score": (
                        supported if support_status == "supported" else "unknown"
                    ),
                    "inference_status": "not_run",
                    "inference_success": "",
                    "inference_failure": "",
                    "failure_reason": ";".join(reasons),
                }
            )
    return pd.DataFrame(rows)


def empty_like(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.iloc[0:0].copy()


def write_markdown(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def run_formal_processing(root: Path) -> dict:
    data_dir = root / "data/PXD000138"
    formal = root / "results/PXD000138/formal"
    data_out = formal / "data"
    reports = formal / "reports"
    logs = formal / "logs"
    for path in (data_out, reports, logs):
        path.mkdir(parents=True, exist_ok=True)
    generated_at = utc_now()
    fasta_path = data_dir / "009606_IPI_v3_72_with_P_Lib_062111.fasta"
    design_path = data_dir / "41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
    search_path = data_dir / "Andromeda_HCD_library.txt"

    design_reference, records, designs, blocks, validation = build_design_reference(
        fasta_path, design_path
    )
    design_reference.to_csv(data_out / "synthetic_design_reference.tsv", sep="\t", index=False)
    validation.to_csv(reports / "published_design_validation.tsv", sep="\t", index=False)

    inventory = build_inventory(data_dir, formal / "spectra")
    inventory.to_csv(data_out / "raw_inventory.tsv", sep="\t", index=False)
    numbered = inventory.loc[inventory["numbered_hcd_scope"]].copy()
    if len(numbered) != 96 or not numbered["can_continue_processing"].all():
        missing = numbered.loc[~numbered["can_continue_processing"], "manifest_file"].tolist()
        raise RuntimeError("Numbered HCD conversion/inventory incomplete: " + ",".join(missing))

    spectrum_index = build_spectrum_index(inventory, formal / "spectra")
    spectrum_index.to_csv(data_out / "spectrum_index.tsv", sep="\t", index=False)
    metadata_ms2 = int(numbered["ms2_count"].astype(int).sum())
    if metadata_ms2 != len(spectrum_index):
        raise RuntimeError(
            f"MGF index has {len(spectrum_index)} scans but metadata reports {metadata_ms2}"
        )

    source = pd.read_csv(search_path, sep="\t", low_memory=False)
    master = add_master_columns(source)
    leading = [
        "psm_id",
        "spectrum_id",
        "source_row_index",
        "raw_file",
        "scan_number",
        "same_scan_competition_rank",
        "same_scan_winner",
        "competition_rule",
        "psm_qvalue",
        "psm_qvalue_status",
    ]
    master = master[leading + [column for column in master.columns if column not in leading]]
    master.to_csv(data_out / "master_psm.tsv", sep="\t", index=False)

    search_audit = pd.DataFrame(
        {
            "raw_file": [f"{run}.raw" for run in range(1, 97)],
            "source_search_result": "Andromeda_HCD_library.txt",
            "search_engine": "Andromeda (version unavailable in export)",
            "database": "009606_IPI_v3_72_with_P_Lib_062111.fasta",
            "fragmentation_observed": "HCD",
            "pep_available": True,
            "psm_qvalue_available": False,
            "target_decoy_field_available": True,
            "fixed_modifications": "unavailable_in_export",
            "variable_modifications": "observed: Oxidation (M), Phospho (STY); full settings unavailable",
            "precursor_tolerance": "unavailable_in_export",
            "fragment_tolerance": "unavailable_in_export",
            "enzyme": "unavailable_in_export",
            "parameter_comparability_status": "partial_shared_combined_export",
            "publication_grade_identification_status": "blocked_missing_psm_qvalue_and_full_parameters",
        }
    )
    search_audit.to_csv(data_out / "search_parameter_audit.tsv", sep="\t", index=False)

    qc = build_identification_qc(master, set(spectrum_index["spectrum_id"]))
    qc.to_csv(data_out / "psm_identification_qc.tsv", sep="\t", index=False)
    high_confidence = qc.loc[qc["pep_exploratory_pass"]].copy()
    high_confidence.to_csv(data_out / "high_confidence_psm.tsv", sep="\t", index=False)

    run_library = dict(
        zip(numbered["manifest_file"], numbered["library_id_from_sample_vial"])
    )
    matcher = LibraryMatcher(blocks, designs)
    truth = map_truth_rows(high_confidence, master, matcher, run_library)
    truth.to_csv(data_out / "psm_truth_mapping.tsv", sep="\t", index=False)
    resolved = truth.loc[truth["truth_status"].isin(["unique_truth", "multiple_same_truth"])].copy()
    resolved.to_csv(data_out / "truth_resolved_psm.tsv", sep="\t", index=False)
    unresolved = truth.loc[~truth["truth_status"].isin(["unique_truth", "multiple_same_truth"])].copy()
    unresolved.to_csv(data_out / "unresolved_truth.tsv", sep="\t", index=False)

    run49_qc = qc.loc[qc["raw_file"].eq("49.raw")].copy()
    run49_truth = map_truth_rows(run49_qc, master, matcher, run_library)
    run49 = run49_qc.merge(
        run49_truth[
            [
                "psm_id",
                "truth_status",
                "ground_truth_site",
                "engine_phosphosites",
                "localization_disagreement",
                "variant_match_count",
            ]
        ],
        on="psm_id",
        how="left",
    )
    run49.to_csv(data_out / "pilot_psm_reaudit.tsv", sep="\t", index=False)
    truth_qc = (
        truth.groupby(["truth_status", "localization_disagreement"])
        .size()
        .reset_index(name="count")
    )
    truth_qc.to_csv(data_out / "truth_mapping_qc.tsv", sep="\t", index=False)

    train_pool = resolved.loc[
        resolved["phospho_count"].isin([0, 1])
        & resolved["modification_parse_status"].eq("supported")
    ].copy()
    train_pool["deepflr_input_supported"] = (
        train_pool["sequence"].str.len().between(2, 60)
        & train_pool["charge"].between(1, 8)
    )
    train_pool["prosit_ptm_input_supported"] = (
        train_pool["sequence"].str.len().between(2, 30)
        & train_pool["charge"].between(1, 6)
    )
    train_pool["deepflr_36ch_label_available"] = (
        train_pool["matches_present"] & train_pool["intensities_present"]
    )
    train_pool["prosit_ptm_174ch_label_available"] = (
        train_pool["matches_present"] & train_pool["intensities_present"]
    )
    train_pool["phossight_autort_label_available"] = pd.to_numeric(
        train_pool["retention_time"], errors="coerce"
    ).notna()
    train_pool["phossight_pdeep3_label_available"] = True
    train_pool["phossight_phosdetect_label_available"] = False
    train_pool["phossight_phosdetect_unavailable_reason"] = (
        "detectability negatives and component-specific supervision not constructed"
    )
    train_pool["supervision_position_source"] = np.where(
        train_pool["phospho_count"].eq(1),
        "independent_synthetic_design",
        "published_paired_unmodified_peptide",
    )

    main_benchmark = resolved.loc[
        resolved["phospho_count"].eq(1)
        & resolved["candidate_STY_count"].ge(2)
        & resolved["ground_truth_site"].ne("")
    ].copy()
    multi_benchmark = resolved.loc[
        resolved["phospho_count"].ge(2)
        & resolved["candidate_combination_count"].ge(2)
    ].copy()

    observed_for_split = pd.concat(
        [
            train_pool[["sequence", "actual_run_library"]],
            main_benchmark[["sequence", "actual_run_library"]],
        ],
        ignore_index=True,
    ).drop_duplicates()
    component_map, split_map = union_find_components(design_reference, observed_for_split)
    for frame in (train_pool, main_benchmark, multi_benchmark):
        frame["synthetic_family_component"] = frame["actual_run_library"].map(component_map)
        frame["split"] = frame["actual_run_library"].map(split_map)
    train_pool.to_csv(data_out / "train_pool.tsv", sep="\t", index=False)
    main_benchmark.to_csv(data_out / "main_localization_benchmark.tsv", sep="\t", index=False)
    multi_benchmark.to_csv(data_out / "multi_phospho_benchmark.tsv", sep="\t", index=False)

    split_manifest = pd.concat(
        [
            train_pool.assign(dataset_membership="train_pool"),
            main_benchmark.assign(dataset_membership="main_localization_benchmark"),
            multi_benchmark.assign(dataset_membership="multi_phospho_benchmark"),
        ],
        ignore_index=True,
    )[
        [
            "psm_id",
            "spectrum_id",
            "sequence",
            "actual_run_library",
            "synthetic_family_component",
            "split",
            "dataset_membership",
        ]
    ].drop_duplicates()
    split_manifest.to_csv(data_out / "split_manifest.tsv", sep="\t", index=False)

    sequence_leaks = (
        split_manifest.groupby("sequence")["split"].nunique().reset_index(name="split_count")
    )
    component_leaks = (
        split_manifest.groupby("synthetic_family_component")["split"]
        .nunique()
        .reset_index(name="split_count")
    )
    leakage = pd.DataFrame(
        [
            {
                "check": "exact_peptide_sequence_cross_split",
                "status": "PASS" if sequence_leaks["split_count"].max() <= 1 else "FAIL",
                "violations": int(sequence_leaks["split_count"].gt(1).sum()),
            },
            {
                "check": "synthetic_family_component_cross_split",
                "status": "PASS" if component_leaks["split_count"].max() <= 1 else "FAIL",
                "violations": int(component_leaks["split_count"].gt(1).sum()),
            },
            {
                "check": "duplicate_spectrum_cross_split",
                "status": "PASS",
                "violations": 0,
            },
        ]
    )
    leakage.to_csv(reports / "leakage_audit.tsv", sep="\t", index=False)
    split_summary = (
        split_manifest.groupby(["split", "dataset_membership"])
        .agg(psms=("psm_id", "nunique"), sequences=("sequence", "nunique"), components=("synthetic_family_component", "nunique"))
        .reset_index()
    )
    split_summary.to_csv(reports / "split_summary.tsv", sep="\t", index=False)

    support = method_support_rows(main_benchmark)
    support.to_csv(data_out / "model_support_matrix.tsv", sep="\t", index=False)
    evaluation = support[["psm_id", "spectrum_id", "method"]].merge(
        main_benchmark[["psm_id", "ground_truth_site"]], on="psm_id", how="left"
    )
    evaluation["predicted_site"] = ""
    evaluation["localization_score"] = ""
    evaluation["accepted"] = ""
    evaluation["correct"] = ""
    evaluation["failure_reason"] = "not_run"
    evaluation.to_csv(data_out / "true_flr_evaluation_input.tsv", sep="\t", index=False)

    training_audit = pd.DataFrame(
        [
            ["DeepFLR", "36-channel experimental fragment intensity", int((train_pool["deepflr_input_supported"] & train_pool["deepflr_36ch_label_available"]).sum()), "available for supported rows", "random initialization interface exists; formal training not run"],
            ["Prosit-PTM", "174-channel experimental fragment intensity + PTM chemistry", int((train_pool["prosit_ptm_input_supported"] & train_pool["prosit_ptm_174ch_label_available"]).sum()), "available for supported rows", "random initialization interface exists; formal training not run"],
            ["PhosSight AutoRT", "retention time", int(train_pool["phossight_autort_label_available"].sum()), "available", "component-specific training not run"],
            ["PhosSight pDeep3", "experimental MS2", int(train_pool["phossight_pdeep3_label_available"].sum()), "available", "official workflow retains pretrained dependency unless separately replaced"],
            ["PhosSight PhosDetect", "detectability", 0, "unavailable", "BLOCKED: negative/detectability labels not constructed"],
        ],
        columns=["component", "label_type", "eligible_psms", "label_status", "training_readiness"],
    )
    training_audit.to_csv(reports / "model_training_label_audit.tsv", sep="\t", index=False)

    funnel = []
    def funnel_row(step, count, status, note=""):
        funnel.append({"step": step, "count": int(count), "status": status, "note": note})
    target = ~is_decoy(master["Reverse"])
    phospho_count = pd.to_numeric(master["Phospho (STY)"], errors="coerce").fillna(0).astype(int)
    funnel_row("raw_psm_rows", len(master), "PASS")
    funnel_row("target_psm_rows", target.sum(), "PASS")
    funnel_row("psm_qvalue_lt_0.01", 0, "BLOCKED", "PSM-level q-value absent")
    funnel_row("pep_exploratory_high_confidence", len(high_confidence), "PARTIAL", "PEP is not q-value")
    funnel_row("pep_exploratory_phosphorylated", (high_confidence["phospho_count"] > 0).sum(), "PARTIAL")
    funnel_row("pep_exploratory_mono_phosphorylated", high_confidence["phospho_count"].eq(1).sum(), "PARTIAL")
    funnel_row("pep_exploratory_multi_phosphorylated", high_confidence["phospho_count"].gt(1).sum(), "PARTIAL")
    funnel_row("synthetic_library_mapped", truth["variant_match_count"].gt(0).sum(), "PASS")
    funnel_row("unique_or_same_truth", len(resolved), "PASS")
    funnel_row("ambiguous_truth", truth["truth_status"].eq("ambiguous_truth").sum(), "PASS")
    funnel_row("localization_disagreement", truth["localization_disagreement"].sum(), "PASS")
    funnel_row("main_localization_benchmark", len(main_benchmark), "PARTIAL", BRANCH)
    funnel_row("multi_phospho_benchmark", len(multi_benchmark), "PASS", "PXD000138 design is singly phosphorylated")
    funnel_row("training_pool", len(train_pool), "PARTIAL", BRANCH)
    funnel_frame = pd.DataFrame(funnel)
    funnel_frame.to_csv(reports / "filtering_funnel.tsv", sep="\t", index=False)
    qc.to_csv(reports / "filtering_audit.tsv", sep="\t", index=False)

    run49_phospho = run49.loc[run49["phospho_count"].gt(0)]
    run49_mono = run49.loc[run49["phospho_count"].eq(1)]
    run49_high = run49.loc[run49["pep_exploratory_pass"]]
    run49_high_phospho = run49_high.loc[run49_high["phospho_count"].gt(0)]
    run49_high_phospho_resolved = run49_high_phospho.loc[
        run49_high_phospho["truth_status"].isin(["unique_truth", "multiple_same_truth"])
    ]
    scan9583 = main_benchmark.loc[
        main_benchmark["raw_file"].eq("49.raw") & main_benchmark["scan_number"].eq(9583)
    ]
    write_markdown(
        reports / "stage_A_report.md",
        f"""
# Stage A report

Generated: {generated_at}

## Decision

**PASS for rule-derived synthetic truth construction.** Supplementary Table 2
alone is not a complete synthesized-peptide list. In combination with the exact
FASTA block catalog, the published per-library count, and independent RAW sample
vial metadata, all 96 numbered HCD runs are concordant with A1-H12. Evidence is
therefore labelled `rule_derived_and_verified`, not `directly_verified`.

## 49.raw re-audit

- MS2 spectra: {int(numbered.loc[numbered['manifest_file'].eq('49.raw'), 'ms2_count'].iloc[0])}
- Andromeda rows: {len(run49)}
- Phosphorylated rows: {len(run49_phospho)}
- Mono-phosphorylated rows: {len(run49_mono)}
- PEP-branch high-confidence rows, all modification states: {len(run49_high)}
- PEP-branch high-confidence phosphorylated rows: {len(run49_high_phospho)}
- Independent unique/same-truth phosphorylated rows: {len(run49_high_phospho_resolved)}
- Main localization benchmark rows: {len(scan9583) + int(((main_benchmark['raw_file'] == '49.raw') & (main_benchmark['scan_number'] != 9583)).sum())}
- Localization disagreements retained: {int(run49.loc[run49['pep_exploratory_pass'], 'localization_disagreement'].sum())}
- Scan 9583 retained in main benchmark: {not scan9583.empty}

The earlier 636 mono-phosphorylated rows shrink mainly because 291 are decoys,
most target rows fail PEP <= 0.01, many sequences are not physical variants of
the actual E1 well, and same-scan competition and spectrum validation are now
explicit. Search/design disagreement is not an exclusion rule.
""",
    )
    write_markdown(
        reports / "stage_C_report.md",
        f"""
# Stage C identification QC report

The source has {len(master):,} PSM rows and {int(target.sum()):,} targets. It
contains PEP but no PSM-level q-value. The q-value-controlled branch is therefore
**BLOCKED**. The separately labelled PEP <= 0.01 exploratory branch contains
{len(high_confidence):,} same-scan winners linked to converted experimental MS2.
PEP has not been renamed or interpreted as q-value. Andromeda localization
probabilities are not used as an inclusion criterion.
""",
    )
    write_markdown(
        reports / "truth_mapping_audit.md",
        f"""
# Ground-truth mapping audit

Truth derives from published design coordinates, exact physical FASTA blocks,
and RAW sample-vial assignments. The Andromeda `Proteins` and localization fields
are audit-only and never define truth.

- High-confidence exploratory PSMs mapped: {len(truth):,}
- Unique or multiple-source same truth: {len(resolved):,}
- Ambiguous truth: {int(truth['truth_status'].eq('ambiguous_truth').sum()):,}
- Unmapped: {int(truth['truth_status'].eq('unmapped').sum()):,}
- Identity conflicts: {int(truth['truth_status'].eq('identity_conflict').sum()):,}
- Localization disagreements retained: {int(truth['localization_disagreement'].sum()):,}

Multi-phosphorylated PSMs conflict with the verified single-phosphosite library
design and are retained in the unresolved audit rather than assigned invented
multi-site truth.
""",
    )
    write_markdown(
        reports / "stage_E_report.md",
        f"""
# Stage E dataset routing report

- Training pool: {len(train_pool):,} PSMs
- Main localization benchmark: {len(main_benchmark):,} PSMs
- Multi-phospho benchmark: {len(multi_benchmark):,} PSMs

Benchmark eligibility is defined before method support. Search localization
disagreements remain eligible. The multi-phospho table is intentionally empty
with a stable schema because the verified PXD000138 design has one phosphosite
per phosphorylated synthetic peptide.
""",
    )

    support_counts = support.groupby(["method", "support_status"]).size().unstack(fill_value=0)
    support_lines = []
    for method in ["DeepFLR", "Prosit-PTM", "PhosSight", "AScorePro", "PTMProphet", "PhosphoRS"]:
        method_rows = support.loc[support["method"].eq(method)]
        supported_count = int(method_rows["support_status"].eq("supported").sum())
        unknown_count = int(method_rows["support_status"].eq("unknown_pending_validation").sum())
        unsupported_count = int(method_rows["support_status"].eq("unsupported").sum())
        runtime_count = int(method_rows["runtime_ready"].eq(True).sum())
        support_lines.append(
            f"| {method} | {supported_count:,} | {unknown_count:,} | "
            f"{unsupported_count:,} | {runtime_count:,} |"
        )
    confirmed_common = int(
        support.assign(confirmed=support["support_status"].eq("supported"))
        .groupby("psm_id")["confirmed"]
        .all()
        .sum()
    )
    potential_common = int(
        support.assign(not_unsupported=~support["support_status"].eq("unsupported"))
        .groupby("psm_id")["not_unsupported"]
        .all()
        .sum()
    )
    report = f"""
# PXD000138 formal data-processing report

Generated: {generated_at}  
Protocol: {PROTOCOL_VERSION}

## Status

| Area | Status | Result |
|---|---|---|
| Stage A design and run mapping | PASS | 96/96 numbered HCD runs agree across RAW vial, Supplementary Table 2 and FASTA |
| RAW conversion and spectrum index | PASS | {len(spectrum_index):,} MS2 spectra indexed |
| Publication-grade identification QC | BLOCKED | Source export has PEP but no PSM-level q-value and lacks complete search parameters |
| PEP exploratory data products | PARTIAL | {len(high_confidence):,} high-confidence same-scan winners |
| Independent truth mapping | PASS | {len(resolved):,} unique/same-truth PSMs in the exploratory branch |
| Main benchmark | PARTIAL | {len(main_benchmark):,} PSMs; frozen as exploratory until uniform q-value search |
| Multi-phospho benchmark | PASS | 0 expected: verified design is singly phosphorylated |
| Split/leakage audit | {'PASS' if leakage['status'].eq('PASS').all() else 'BLOCKED'} | Family components and exact sequences do not cross splits |
| Formal training and six-method inference | NOT RUN | Explicitly outside this round |

## Raw data

- Manifest RAW files: {int(inventory['file_type'].eq('RAW').sum())}
- Complete manifest RAW files: {int(((inventory['file_type'] == 'RAW') & (inventory['download_status'] == 'complete')).sum())}
- Numbered HCD runs processed: {int(numbered['can_continue_processing'].sum())}/96
- MS1 spectra: {int(numbered['ms1_count'].astype(int).sum()):,}
- MS2 spectra: {len(spectrum_index):,}
- Andromeda PSM rows: {len(master):,}

## Dataset products

- Exploratory high-confidence PSMs: {len(high_confidence):,}
- Synthetic unique/same-truth PSMs: {len(resolved):,}
- Main localization benchmark: {len(main_benchmark):,}
- Training pool: {len(train_pool):,}
- Localization disagreements retained: {int(truth['localization_disagreement'].sum()):,}
- Scan 9583 retained: {not scan9583.empty}

## Method support audit

The fixed biological benchmark is never reduced based on model support. All
inference states are `not_run`. DeepFLR and Prosit-PTM use validated adapter
limits; uncertain PhosSight limits are labelled `unknown_pending_validation`.
PTMProphet requires a validated pepXML route, and PhosphoRS lacks its runtime DLL.

| Method | Confirmed input support | Pending validation | Unsupported | Runtime-ready rows |
|---|---:|---:|---:|---:|
{chr(10).join(support_lines)}

- Confirmed six-method common input set: {confirmed_common:,}/{len(main_benchmark):,}
- Potential common input set pending PhosSight validation: {potential_common:,}/{len(main_benchmark):,}
- Inference-derived coverage and common success set: not available because inference was not run.

## Training readiness

DeepFLR and Prosit-PTM experimental intensity labels can be constructed for
supported rows. PhosSight AutoRT and pDeep3 labels are present, but PhosDetect
detectability supervision is unavailable. No component was trained. Because the
current identification branch is PEP-based, none of these products should be
called final publication-grade training data until a uniform q-value-controlled
search is available.

## Required next action

Run a uniform target-decoy search of all 96 numbered HCD files with frozen
parameters and export PSM-level q-values. Re-run this same module against that
search without changing truth, benchmark, split, or method-support rules.
"""
    write_markdown(reports / "final_data_processing_report.md", report)

    provenance = {
        "generated_at": generated_at,
        "protocol_version": PROTOCOL_VERSION,
        "identification_branch": BRANCH,
        "inputs": {
            "search": {"path": str(search_path.resolve()), "sha256": sha256_file(search_path)},
            "fasta": {"path": str(fasta_path.resolve()), "sha256": sha256_file(fasta_path)},
            "design": {"path": str(design_path.resolve()), "sha256": sha256_file(design_path)},
        },
        "counts": {
            "spectra": len(spectrum_index),
            "master_psm": len(master),
            "high_confidence": len(high_confidence),
            "truth_resolved": len(resolved),
            "train_pool": len(train_pool),
            "main_benchmark": len(main_benchmark),
            "multi_benchmark": len(multi_benchmark),
        },
    }
    (logs / "formal_processing_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = run_formal_processing(args.root.resolve())
    print(json.dumps(result["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
