"""Prepare PXD023665 U2OS biological validation inputs, never synthetic truth."""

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
from phosloc.paths import CODE, DATA as DATA_ROOT

import argparse
import csv
import hashlib
import json
import math
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

from pipelines.prepare_data.benchmark_inputs.prepare_common import RUN_FIELDS, parse_other_modifications, write_tsv
from pipelines.prepare_data.pxd031171.xlsx_stream import iter_sheet_rows
from pipelines.prepare_data.pxd031171.preprocess import SPECTRUM_INDEX_FIELDS


ROOT = DATA_ROOT
DATA = ROOT / "data/PXD023665"
REFERENCE = DATA / "reference"
OUTPUT = ROOT / "results/PXD023665/preprocessing"
PREFIX = "QE3_191209_OPL1025_FR_U2OS_TiOx_"
RUNS = tuple(PREFIX + letter for letter in "ABCDEFGHIJKL")
COHORT = "published_maxquant_msms_candidate_cohort_not_recomputed_qvalue"
BENCHMARK_FIELDS = [
    "psm_id", "spectrum_id", "raw_file", "scan_number", "sequence", "modified_sequence",
    "charge", "precursor_mz", "phospho_count", "candidate_STY_sites", "candidate_STY_count",
    "candidate_combination_count", "fragmentation", "retention_time", "search_score", "pep",
    "psm_qvalue", "identification_branch", "engine_phosphosites",
]
FILTERS = [
    "outside_u2os_scope", "not_top_scoring_psm_for_spectrum", "reverse_psm", "contaminant",
    "invalid_modification_annotation", "not_single_phosphorylated", "score_below_40",
    "delta_score_below_6", "contains_fixed_carbamidomethyl_c", "n_terminal_acetylation",
    "unsupported_modifications", "peptide_length_outside_7_30", "charge_outside_2_6",
    "fewer_than_two_STY_candidates", "not_hcd", "invalid_numeric_measurements",
]


def read_tsv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inventory(output=OUTPUT):
    manifest = {row["fileName"]: row for row in json.loads((DATA / "PXD023665-files.json").read_text())}
    checksums = {row["File-Name"]: row for row in read_tsv(DATA / "data/PXD023665/PXD023665-checksum.tsv")}
    sheet = iter_sheet_rows(REFERENCE / "Sample_labeling.xlsx", "Sheet1")
    header = next(sheet)
    samples = {row["Raw file name"]: row for values in sheet if (row := dict(zip(header, values))).get("Raw file name")}

    def verify(run):
        name = run + ".raw"
        path = DATA / "data" / name
        size = int(manifest[name]["fileSizeBytes"])
        if int(checksums[name]["File-Size"]) != size:
            raise ValueError(f"conflicting official sizes: {name}")
        md5 = hashlib.md5()
        sha1 = hashlib.sha1()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                md5.update(block)
                sha1.update(block)
        actual = md5.hexdigest()
        expected_md5 = checksums[name]["File-MD5Checksum"].zfill(32)
        expected_sha1 = manifest[name].get("checksum", "")
        size_verified = path.stat().st_size == size
        md5_verified = actual == expected_md5
        sha1_matches = sha1.hexdigest() == expected_sha1
        sample = samples[name]
        return {"run_id": run, "raw_file": name, "raw_path": str(path.resolve()),
                "bytes": path.stat().st_size, "expected_bytes": size,
                "size_verified": size_verified,
                "md5": actual, "expected_md5": expected_md5,
                "md5_verified": md5_verified,
                "sha1": sha1.hexdigest(), "pride_checksum_untyped": expected_sha1,
                "sha1_matches_pride_checksum": sha1_matches,
                "integrity_pass": size_verified and md5_verified and sha1_matches,
                "sample_label": sample["Sample label"], "database": sample["FASTA"],
                "extraction": "RNA-Bee" if sample["RNAB"] == "1" else "Urea",
                "irradiated": sample["Irradiated"] == "1"}

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(verify, RUNS))
    write_tsv(output / "reference/run_metadata.tsv", rows, list(rows[0]))
    leftovers = [{"path": str(path.resolve()), "bytes": path.stat().st_size,
                  "expected_bytes": manifest.get(path.name, {}).get("fileSizeBytes", ""),
                  "action": "excluded_noncanonical_download_fragment"}
                 for path in sorted((DATA / "data/PXD023665").glob("*.raw"))]
    write_tsv(output / "qc/ignored_download_fragments.tsv", leftovers,
              ["path", "bytes", "expected_bytes", "action"])
    summary = {"dataset": "PXD023665", "runs": len(rows), "raw_md5_verified": len(rows),
               "raw_bytes": sum(row["bytes"] for row in rows), "ignored_fragments": len(leftovers),
               "independent_localization_truth": False,
               "scope": "U2OS A-L only; other tissues not downloaded/processed"}
    summary["raw_md5_verified"] = sum(row["md5_verified"] for row in rows)
    summary["raw_integrity_pass"] = sum(row["integrity_pass"] for row in rows)
    summary["integrity_status"] = "pass" if all(row["integrity_pass"] for row in rows) else "blocked"
    summary["md5_reference"] = str(DATA / "data/PXD023665/PXD023665-checksum.tsv")
    summary["md5_reference_provenance"] = "local supplied checksum table; remote archive copy not found"
    summary["pride_checksum_algorithm"] = "API does not specify algorithm; SHA1 comparison is diagnostic only"
    save_json(output / "qc/inventory_summary.json", summary)
    if summary["integrity_status"] != "pass":
        raise ValueError(f"RAW integrity gate blocked; inspect {output / 'reference/run_metadata.tsv'}")
    return summary


def require_raw_integrity(output=OUTPUT):
    """Never silently materialize an incomplete, condition-biased run subset."""
    rows = list(read_tsv(output / "reference/run_metadata.tsv"))
    if {row["run_id"] for row in rows} != set(RUNS) or len(rows) != len(RUNS):
        raise ValueError("expected all twelve U2OS runs")
    failed = [row["run_id"] for row in rows if str(row["integrity_pass"]).lower() != "true"]
    if failed:
        raise ValueError("RAW integrity gate blocked: " + ", ".join(failed))
    return rows


def require_conversion_sources(output=OUTPUT):
    """Bind all runs to reference-matching or independently corroborated bytes.

    Historical integrity flags are never changed by a current-archive exception.
    Conversion still rehashes the selected file before reading it.
    """
    rows = list(read_tsv(output / "reference/run_metadata.tsv"))
    if len(rows) != len(RUNS) or {r["run_id"] for r in rows} != set(RUNS):
        raise ValueError("expected all twelve U2OS runs")
    if all(r["integrity_pass"].lower() == "true" for r in rows):
        return [dict(r, source_verification_status="local_matches_both_references") for r in rows]
    path = output / "qc/raw_reconciliation.json"
    if not path.is_file():
        raise ValueError("RAW integrity gate blocked: independent source reconciliation required")
    proof = json.loads(path.read_text())
    records = proof["runs"]
    if (proof.get("dataset") != "PXD023665" or proof.get("unresolved_runs")
            or len(records) != len(RUNS) or {r["run_id"] for r in records} != set(RUNS)):
        raise ValueError("incomplete RAW source reconciliation")
    by_run = {r["run_id"]: r for r in records}
    selected = []
    for row in rows:
        record = by_run[row["run_id"]]
        if (record["original_path"] != row["raw_path"]
                or record["original_hashes"]["md5"] != row["md5"]
                or record["original_hashes"]["sha1"] != row["sha1"]
                or record["expected_md5"] != row["expected_md5"]
                or record["pride_checksum_untyped"] != row["pride_checksum_untyped"]):
            raise ValueError("RAW reconciliation no longer matches inventory")
        status = record["status"]
        if status == "local_matches_both_references":
            if row["integrity_pass"].lower() != "true" or record["selected_path"] != row["raw_path"]:
                raise ValueError("invalid reference-matching RAW selection")
            hashes = record["original_hashes"]
        elif status == "user_confirmed_source":
            if (proof.get("source_confirmation") != "User confirmed RAW provenance and requested conversion"
                    or record["selected_path"] != row["raw_path"]):
                raise ValueError("invalid user-confirmed source record")
            hashes = record["original_hashes"]
        elif status in {"independent_source_matches_both_references",
                        "current_source_corroborated_historical_checksums_unresolved"}:
            expected_url = ("https://ftp.pride.ebi.ac.uk/pride/data/archive/2021/04/"
                            f"PXD023665/{row['raw_file']}")
            if record.get("source_url") != expected_url:
                raise ValueError("unexpected source archive URL")
            if status.startswith("independent_source"):
                if (record["selected_path"] != record["source_copy_path"]
                        or record["source_hashes"]["md5"] != row["expected_md5"]
                        or record["source_hashes"]["sha1"] != row["pride_checksum_untyped"]):
                    raise ValueError("source copy does not match references")
            elif (record["selected_path"] != row["raw_path"]
                  or record["original_hashes"] != record["source_hashes"]):
                raise ValueError("historical exception requires an identical complete source copy")
            source = Path(record["source_copy_path"])
            if not source.is_file() or source.stat().st_size != int(row["expected_bytes"]):
                raise ValueError("missing complete independent source copy")
            hashes = record["source_hashes"]
        else:
            raise ValueError(f"unresolved RAW source: {row['run_id']}")
        raw = Path(record["selected_path"])
        if not raw.is_file() or raw.stat().st_size != int(row["expected_bytes"]):
            raise ValueError("missing or wrong-sized selected RAW")
        selected.append(dict(row, raw_path=str(raw), md5=hashes["md5"], sha1=hashes["sha1"],
                             source_verification_status=status))
    return selected


def parse_modified_sequence(sequence, modified):
    """Accept both MaxQuant pS and S(ph), preserving every modification."""
    text = modified.strip("_")
    acetyl = text.startswith("(ac)")
    if acetyl:
        text = text[4:]
    reconstructed, phospho, oxidation, unsupported = [], [], [], []
    cursor = 0
    while cursor < len(text):
        prefix_phospho = text[cursor] == "p"
        if prefix_phospho:
            cursor += 1
        if cursor >= len(text) or not ("A" <= text[cursor] <= "Z"):
            raise ValueError(f"unrecognized modified sequence at offset {cursor}: {modified}")
        residue = text[cursor]
        reconstructed.append(residue)
        position = len(reconstructed)
        cursor += 1
        annotations = []
        while cursor < len(text) and text[cursor] == "(":
            closing = text.find(")", cursor)
            if closing == -1:
                raise ValueError(f"unclosed modification: {modified}")
            annotations.append(text[cursor + 1:closing])
            cursor = closing + 1
        if prefix_phospho and "ph" in annotations:
            raise ValueError("duplicate phosphorylation annotation")
        if prefix_phospho or "ph" in annotations:
            if residue not in "STY":
                raise ValueError("phosphorylation at non-STY residue")
            phospho.append(position)
        for annotation in annotations:
            if annotation == "ox" and residue == "M":
                oxidation.append(position)
            elif annotation != "ph":
                unsupported.append(f"{position}:{annotation}")
    if "".join(reconstructed) != sequence:
        raise ValueError(f"sequence reconstruction mismatch: {modified} != {sequence}")
    normalized = "_" + ("(ac)" if acetyl else "") + "".join(
        residue + ("(ox)" if position in oxidation else "")
        + ("(ph)" if position in phospho else "")
        for position, residue in enumerate(sequence, 1)
    ) + "_"
    return normalized, tuple(phospho), tuple(oxidation), acetyl, tuple(unsupported)


def normalize_row(source):
    run = source["Raw file"]
    raw_file = run + ".raw"
    sequence = source["Sequence"]
    declared = int(source["Phospho (STY)"] or 0)
    parse_error = ""
    try:
        modified, sites, oxidation, acetyl, unsupported = parse_modified_sequence(
            sequence, source["Modified sequence"]
        )
        if len(sites) != declared:
            raise ValueError("declared and annotated phosphorylation counts disagree")
        if len(oxidation) != int(source["Oxidation (M)"] or 0):
            raise ValueError("declared and annotated oxidation counts disagree")
        if acetyl != bool(int(source["Acetyl (Protein N-term)"] or 0)):
            raise ValueError("declared and annotated acetylation disagree")
    except ValueError as exc:
        modified, sites, oxidation, acetyl, unsupported = source["Modified sequence"], (), (), False, ()
        parse_error = str(exc)
    candidates = [pos for pos, residue in enumerate(sequence, 1) if residue in "STY"]
    return {
        "psm_id": "PXD023665:MQ:" + source["id"],
        "source_id": int(source["id"]),
        "spectrum_id": f"PXD023665:{raw_file}:scan={int(source['Scan number'])}",
        "run_id": run, "raw_file": raw_file, "scan_number": int(source["Scan number"]),
        "sequence": sequence, "source_modified_sequence": source["Modified sequence"],
        "modified_sequence": modified, "charge": int(source["Charge"]),
        "precursor_mz": float(source["m/z"]), "phospho_count": declared,
        "candidate_STY_sites": ";".join(map(str, candidates)), "candidate_STY_count": len(candidates),
        "candidate_combination_count": math.comb(len(candidates), declared) if 0 <= declared <= len(candidates) else 0,
        "fragmentation": source["Fragmentation"], "retention_time": float(source["Retention time"]),
        "search_score": float(source["Score"]), "delta_score": float(source["Delta score"] or 0),
        "pep": float(source["PEP"]), "psm_qvalue": "", "identification_branch": COHORT,
        "target_decoy": "decoy" if source["Reverse"] == "+" or "REV__" in source["Proteins"] else "target",
        "contaminant": "CON__" in source["Proteins"], "proteins": source["Proteins"],
        "engine_phosphosites": ";".join(map(str, sites)),
        "oxidation_sites": ";".join(map(str, oxidation)), "nterm_acetyl": acetyl,
        "unsupported_modifications": ";".join(unsupported), "parse_error": parse_error,
        "engine_localization_probability": source["Localization prob"], "source_psm_type": source["Type"],
        "source_modifications": source["Modifications"],
        "mass_error_da": source["Mass error [Da]"], "matched_peaks": source["Number of Matches"],
        "intensity_coverage": source["Intensity coverage"], "peak_coverage": source["Peak coverage"],
        "rank": 0,
    }


def rank_psms(rows):
    """Compete targets/decoys before chemistry or compatibility filtering."""
    ordered = sorted(rows, key=lambda r: (r["spectrum_id"], -r["search_score"], r["pep"], r["source_id"]))
    counts = Counter()
    for row in ordered:
        counts[row["spectrum_id"]] += 1
        row["rank"] = counts[row["spectrum_id"]]
    return counts


def exclusion_reasons(row):
    tests = [
        row["run_id"] not in RUNS,
        row["rank"] != 1,
        row["target_decoy"] != "target",
        bool(row["contaminant"]),
        bool(row["parse_error"]),
        row["phospho_count"] != 1,
        row["search_score"] < 40,
        row["delta_score"] < 6,
        "C" in row["sequence"],
        row["nterm_acetyl"],
        bool(row["unsupported_modifications"]),
        not 7 <= len(row["sequence"]) <= 30,
        not 2 <= row["charge"] <= 6,
        row["candidate_STY_count"] < 2,
        row["fragmentation"].upper() != "HCD",
        not (all(math.isfinite(row[key]) for key in ("precursor_mz", "pep", "search_score", "retention_time", "delta_score"))
             and row["precursor_mz"] > 0 and row["retention_time"] >= 0 and 0 <= row["pep"] <= 1),
    ]
    return [name for name, failed in zip(FILTERS, tests) if failed]


def verify_msms_source(reference):
    proof = json.loads((reference / "source_verification.json").read_text())
    item = next(row for row in proof["members"] if row["member"] == "msms.txt")
    path = reference / "msms.txt"
    crc = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    if path.stat().st_size != item["bytes"] or f"{crc:08x}" != item["crc32"]:
        raise ValueError("published msms source failed ZIP CRC/size verification")
    return path


def identifications(output=OUTPUT, reference=REFERENCE / "maxquant_U2OS"):
    source = verify_msms_source(reference)
    parameters = {row["Parameter"]: row["Value"] for row in read_tsv(reference / "parameters.txt")}
    if parameters.get("PSM FDR") != "0.01":
        raise ValueError("unexpected published MaxQuant FDR configuration")
    rows = [normalize_row(row) for row in read_tsv(source)]
    if not rows or len({row["psm_id"] for row in rows}) != len(rows):
        raise ValueError("empty source or duplicate MaxQuant PSM IDs")
    counts = rank_psms(rows)
    selected, multi, audits = [], [], []
    first_reasons, all_reasons = Counter(), Counter()
    for row in rows:
        reasons = exclusion_reasons(row)
        first_reasons[reasons[0] if reasons else "included"] += 1
        all_reasons.update(reasons)
        if not reasons:
            selected.append(row)
        if (row["run_id"] in RUNS and row["rank"] == 1 and row["target_decoy"] == "target"
                and row["phospho_count"] > 1):
            multi.append(row)
        audits.append({"psm_id": row["psm_id"], "spectrum_id": row["spectrum_id"],
                       "included": not reasons, "first_exclusion_reason": reasons[0] if reasons else "",
                       "all_exclusion_reasons": ";".join(reasons)})
    write_tsv(output / "identifications/normalized_psms.tsv", rows, list(rows[0]))
    write_tsv(output / "candidate_cohorts/main_singlephospho_psms.tsv", selected, BENCHMARK_FIELDS)
    write_tsv(output / "candidate_cohorts/multiphospho_top_psms_audit.tsv", multi, list(rows[0]))
    write_tsv(output / "qc/filter_audit.tsv", audits, list(audits[0]))
    remaining = len(rows)
    waterfall = [{"step": 0, "criterion": "all_published_msms_rows", "removed_psms": 0, "remaining_psms": remaining}]
    for step, name in enumerate(FILTERS, 1):
        removed = first_reasons[name]
        remaining -= removed
        waterfall.append({"step": step, "criterion": name, "removed_psms": removed, "remaining_psms": remaining})
    if remaining != len(selected):
        raise ValueError("filter audit reconciliation failed")
    write_tsv(output / "qc/filter_waterfall.tsv", waterfall, list(waterfall[0]))
    by_run = []
    for run in RUNS:
        chosen = [row for row in selected if row["run_id"] == run]
        by_run.append({"run_id": run, "source_psms": sum(row["run_id"] == run for row in rows),
                       "candidate_psms": len(chosen), "unique_sequences": len({row["sequence"] for row in chosen}),
                       "STY_candidate_positions_summed_over_psms": sum(row["candidate_STY_count"] for row in chosen)})
    write_tsv(output / "qc/run_counts.tsv", by_run, list(by_run[0]))
    summary = {
        "dataset": "PXD023665", "status": "identification_only_not_released_six_tool_inputs",
        "source_psms": len(rows), "source_runs": sorted({row["run_id"] for row in rows}),
        "source_targets": sum(row["target_decoy"] == "target" for row in rows),
        "source_decoys": sum(row["target_decoy"] == "decoy" for row in rows),
        "spectra_with_multiple_psms": sum(value > 1 for value in counts.values()),
        "singlephospho_candidate_psms": len(selected), "unique_sequences": len({row["sequence"] for row in selected}),
        "engine_localized_peptidoforms_not_truth": len({row["modified_sequence"] for row in selected}),
        "STY_candidate_positions_summed_over_psms": sum(row["candidate_STY_count"] for row in selected),
        "multiphospho_top_psms_for_audit": len(multi),
        "first_exclusion_counts": dict(first_reasons), "overlapping_exclusion_counts": dict(all_reasons),
        "independent_localization_truth": False, "train_val_test_split_created": False,
        "new_search_performed": False, "new_qvalues_computed": False, "per_psm_qvalues_available": False,
        "published_psm_fdr_configuration": parameters["PSM FDR"],
        "psm_fdr_membership_verified": False,
        "cohort": COHORT, "search_localization_used_for_filtering": False,
        "source_scope": "direct msms.txt rows; no match-between-runs propagated identifications",
        "common_chemistry_policy": "C-free, non-acetylated; only phosphorylation and optional M oxidation",
        "normalized_collision_energy": 0.26,
        "collision_energy_source": "PRIDE project sample/data processing protocol: HCD NCE 26%",
        "counts_unit": "PSMs unless explicitly named otherwise; no count is an independent true-site count",
    }
    save_json(output / "qc/identification_summary.json", summary)
    return summary


def audit_identifications(output=OUTPUT):
    """Check the saved candidate table, not just the in-memory filter counts."""
    summary = json.loads((output / "qc/identification_summary.json").read_text())
    rows = list(read_tsv(output / "candidate_cohorts/main_singlephospho_psms.tsv"))
    if not rows or len(rows) != summary["singlephospho_candidate_psms"]:
        raise ValueError("candidate table does not match identification summary")
    for key in ("psm_id", "spectrum_id"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"duplicate candidate {key}")
    candidate_ids = {row["psm_id"] for row in rows}
    lineage = set()
    for row in read_tsv(output / "identifications/normalized_psms.tsv"):
        if row["psm_id"] not in candidate_ids:
            continue
        if (row["rank"] != "1" or row["target_decoy"] != "target"
                or row["contaminant"] != "False" or row["parse_error"]):
            raise ValueError("invalid candidate source lineage")
        lineage.add(row["psm_id"])
    if lineage != candidate_ids:
        raise ValueError("candidate source lineage is incomplete")
    for row in rows:
        parse_other_modifications(row["sequence"], row["modified_sequence"])
        sites = [pos for pos, residue in enumerate(row["sequence"], 1) if residue in "STY"]
        if (row["candidate_STY_sites"] != ";".join(map(str, sites))
                or int(row["candidate_STY_count"]) != len(sites)
                or int(row["candidate_combination_count"]) != len(sites)
                or row["phospho_count"] != "1" or len(sites) < 2):
            raise ValueError("inconsistent candidate enumeration")
        if row["psm_qvalue"] or row["identification_branch"] != COHORT:
            raise ValueError("candidate q-value provenance was changed")
    waterfall = list(read_tsv(output / "qc/filter_waterfall.tsv"))
    remaining = summary["source_psms"]
    for row in waterfall:
        remaining -= int(row["removed_psms"])
        if remaining != int(row["remaining_psms"]):
            raise ValueError("saved filter waterfall is inconsistent")
    if remaining != len(rows):
        raise ValueError("saved waterfall final count does not match candidates")
    run_counts = list(read_tsv(output / "qc/run_counts.tsv"))
    if sum(int(row["candidate_psms"]) for row in run_counts) != len(rows):
        raise ValueError("run counts do not reconcile")
    result = {"candidate_table_validation": "pass", "candidate_psms": len(rows),
              "unique_sequences": len({row["sequence"] for row in rows}),
              "candidate_isoforms": sum(int(row["candidate_combination_count"]) for row in rows),
              "shared_modification_parser_compatible": True, "source_lineage_verified": True,
              "filter_waterfall_reconciled": True, "numeric_qvalues_available": False,
              "independent_localization_truth": False,
              "spectrum_mapping_validated_by_this_audit": False}
    try:
        require_raw_integrity(output)
        result["raw_integrity_gate"] = "pass"
    except (ValueError, OSError) as exc:
        result["raw_integrity_gate"] = "blocked"
        result["raw_integrity_blocker"] = str(exc)
    save_json(output / "qc/candidate_validation.json", result)
    return result


def parse_mgf_index(path, raw_file):
    current = None
    peak_count = 0
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "BEGIN IONS":
                if current is not None:
                    raise ValueError("nested MGF block")
                current, peak_count = {}, 0
            elif line == "END IONS":
                if current is None:
                    raise ValueError("MGF end without begin")
                scan = int(current["SCANS"])
                mz = float(current["PEPMASS"].split()[0])
                if scan <= 0 or not math.isfinite(mz) or mz <= 0 or peak_count == 0:
                    raise ValueError("invalid or empty MGF spectrum")
                yield {"spectrum_id": f"PXD023665:{raw_file}:scan={scan}", "raw_file": raw_file,
                       "scan_number": scan, "title": current.get("TITLE", ""),
                       "rt_seconds": current.get("RTINSECONDS", ""), "precursor_mz": mz,
                       "precursor_charge": current.get("CHARGE", "").rstrip("+"),
                       "peak_count": peak_count, "source_mgf": str(path.resolve())}
                current = None
            elif current is not None and "=" in line:
                key, value = line.split("=", 1)
                current[key] = value
            elif current is not None and line:
                mz, intensity = map(float, line.split())
                if not math.isfinite(mz) or not math.isfinite(intensity) or mz <= 0 or intensity < 0:
                    raise ValueError("invalid MGF peak")
                peak_count += 1
    if current is not None:
        raise ValueError("truncated MGF: unclosed spectrum")


def validate_conversion(path, suffix, raw_file):
    if suffix == "mgf":
        ids = [row["spectrum_id"] for row in parse_mgf_index(path, raw_file)]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("empty or duplicate-scan MGF")
        return {"spectra": len(ids), "block_closure_verified": True}
    count, expected, indexed = 0, None, False
    root_name = None
    for event, element in ET.iterparse(path, events=("start", "end")):
        name = element.tag.rsplit("}", 1)[-1]
        if event == "start":
            if root_name is None:
                root_name = name
            if name == "spectrumList":
                expected = int(element.attrib["count"])
            elif name == "indexList":
                indexed = True
        else:
            if name == "spectrum":
                count += 1
            element.clear()
    if root_name != "indexedmzML" or not indexed or count != expected or not count:
        raise ValueError("incomplete indexed mzML")
    return {"spectra": count, "xml_complete": True, "indexed": True}


def assets(output=OUTPUT):
    runs = require_conversion_sources(output)
    spectra, assets_rows = [], []
    for run in runs:
        run_id, raw_file = run["run_id"], run["raw_file"]
        directory = output / "spectra" / run_id
        mgf = directory / f"{run_id}.mgf"
        indexed = directory / f"{run_id}.indexed.mzML"
        for suffix, path in (("mgf", mgf), ("indexed.mzML", indexed)):
            marker = json.loads((directory / f"{suffix}.complete.json").read_text())
            if (marker["raw_md5"] != run["md5"] or marker["bytes"] != path.stat().st_size
                    or marker.get("exit_code") != 0 or not marker.get("validation")):
                raise ValueError(f"missing, stale or unvalidated conversion: {path}")
        spectra.extend(parse_mgf_index(mgf, raw_file))
        metadata = directory / f"{run_id}-metadata.txt"
        assets_rows.append({"raw_file": raw_file, "run_id": run_id,
            "raw_path": run["raw_path"], "raw_available": True,
            "mgf_path": str(mgf.resolve()), "mgf_available": True,
            "mzml_path": str(indexed.resolve()), "mzml_available": True,
            "indexed_mzml_path": str(indexed.resolve()), "indexed_mzml_available": True,
            "metadata_path": str(metadata.resolve()), "metadata_available": metadata.is_file(),
            "fragmentation_method": "HCD", "acquisition_method": "Q Exactive HF DDA HCD",
            "normalized_collision_energy": "0.26", "collision_energy_source": "PRIDE published protocol NCE 26%"})
    lookup = {row["spectrum_id"]: row for row in spectra}
    if len(lookup) != len(spectra):
        raise ValueError("duplicate spectrum IDs")
    candidates = list(read_tsv(output / "candidate_cohorts/main_singlephospho_psms.tsv"))
    missing = [row["spectrum_id"] for row in candidates if row["spectrum_id"] not in lookup]
    if missing:
        save_json(output / "qc/missing_candidate_spectra.json", missing)
        raise ValueError(f"{len(missing)} candidate PSMs lack experimental spectra")
    mapping_audit = []
    for row in candidates:
        spectrum = lookup[row["spectrum_id"]]
        rt_delta = abs(float(spectrum["rt_seconds"]) - 60 * float(row["retention_time"]))
        mz_delta = float(spectrum["precursor_mz"]) - float(row["precursor_mz"])
        mapping_audit.append({"spectrum_id": row["spectrum_id"],
            "rt_difference_seconds": rt_delta, "precursor_mz_difference_da": mz_delta,
            "search_charge": row["charge"], "raw_charge": spectrum["precursor_charge"],
            "rt_within_one_second": math.isfinite(rt_delta) and rt_delta <= 1})
    write_tsv(output / "qc/psm_spectrum_mapping.tsv", mapping_audit, list(mapping_audit[0]))
    if any(not r["rt_within_one_second"] for r in mapping_audit):
        raise ValueError("PSM/RAW retention-time mapping differs by more than one second; inspect mapping audit")
    write_tsv(output / "data/spectrum_index.tsv", spectra, SPECTRUM_INDEX_FIELDS)
    write_tsv(output / "data/run_assets.tsv", assets_rows, RUN_FIELDS)
    summary = {"runs": len(runs), "spectra": len(spectra), "mapped_candidate_psms": len(candidates),
               "all_candidate_spectra_present": True, "mzml_is_indexed": True,
               "rt_mapping_within_one_second": True,
               "precursor_note": "m/z and charge differences audited; MaxQuant isotope corrections may differ from RAW headers",
               "source_status_counts": dict(Counter(r["source_verification_status"] for r in runs))}
    save_json(output / "qc/spectrum_asset_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "identifications", "audit", "assets"))
    args = parser.parse_args()
    stages = {"inventory": inventory, "identifications": identifications,
              "audit": audit_identifications, "assets": assets}
    print(json.dumps(stages[args.stage](), indent=2))


if __name__ == "__main__":
    main()
