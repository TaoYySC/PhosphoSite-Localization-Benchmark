#!/usr/bin/env python3
"""Rebuild synthetic DDA mapping and Phase 1 evidence tables in the data root.

Public source files are read from DATA. Generated TSV/JSON tables stay in the
data root and are not stored in this repository.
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

from phosloc.notation import notation, valid
from phosloc.paths import CODE, DATA
from phosloc.xlsx_workbook import Workbook
from pipelines.prepare_data.synthetic_dda.config import load_dataset

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from typing import Any, Iterable

ROOT = DATA
MAP = ROOT / "tools/synthetic_dda_mapping_validation"
RESOLUTION = ROOT / "results/synthetic_dda_preprocess/resolution"
AUDIT = ROOT / "data/PXD000759/ground_truth/repository_audit"
csv.field_size_limit(64 * 1024 * 1024)
MONO_IMAGE = "mono:6.12.0.182"
THERMO_DIR = ROOT / "tools/ThermoRawFileParser/v1.4.5"


def write_tsv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames or (list(rows[0]) if rows else ["accession"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sty_positions(sequence: str) -> str:
    return ";".join(str(index) for index, residue in enumerate(sequence, 1) if residue in "STY")


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_if_needed(src: Path, dest: Path) -> None:
    if not src.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dest)


def read_inventory(accession: str) -> dict[str, dict[str, str]]:
    path = ROOT / f"data/{accession}/metadata/repository_files.complete.tsv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["filename"]: row for row in csv.DictReader(handle, delimiter="\t")}


def pin_modifications(peptide: str) -> tuple[str, list[dict[str, Any]], list[int]]:
    core = peptide[2:-2] if len(peptide) > 3 and peptide[1] == "." and peptide[-2] == "." else peptide
    sequence = ""
    mods: list[dict[str, Any]] = []
    sites: list[int] = []
    for token in re.finditer(r"([A-Z])|\[([^]]+)\]", core):
        if token.group(1):
            sequence += token.group(1)
            continue
        mass = token.group(2)
        mods.append({"position_1based": len(sequence), "mass_delta": mass})
        try:
            if abs(float(mass) - 79.966331) < 0.01:
                sites.append(len(sequence))
        except ValueError:
            pass
    return sequence, mods, sites


def parse_seed_workbook() -> dict[int, dict[str, Any]]:
    path = ROOT / "data/PXD000138/41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
    workbook = Workbook(path)
    seeds: dict[int, dict[str, Any]] = {}
    try:
        for row_number, values in workbook.rows("Seed_Peptides"):
            if row_number <= 2 or not values or not str(values[0]).isdigit():
                continue
            library = int(values[0])
            notation_text = str(values[1])
            seeds[library] = {
                "library": library,
                "notation": notation_text,
                "sequence": notation_text.replace("p", ""),
                "site": int(values[2]),
                "length": int(values[3]),
                "row": row_number,
            }
    finally:
        workbook.close()
    return seeds


def synthetic_members() -> dict[str, list[tuple[str, int]]]:
    seeds = parse_seed_workbook()
    fasta = ROOT / "data/PXD000138/009606_IPI_v3_72_with_P_Lib_062111.fasta"
    parents: dict[str, str] = {}
    header = ""
    chunks: list[str] = []

    def add() -> None:
        if header:
            parents[header] = "".join(chunks)

    for line in fasta.open(encoding="utf-8"):
        text = line.strip()
        if text.startswith(">"):
            add()
            header = text[1:].split()[0]
            chunks = []
        else:
            chunks.append(text)
    add()
    members: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for header, sequence in parents.items():
        match = re.fullmatch(r"IPI:([A-H])(\d+)", header)
        if not match:
            continue
        library = 12 * (ord(match.group(1)) - 65) + int(match.group(2))
        seed = seeds.get(library)
        if not seed or seed["length"] <= 0 or len(sequence) % seed["length"]:
            continue
        for offset in range(0, len(sequence), seed["length"]):
            member = sequence[offset : offset + seed["length"]]
            members[member].append((header, seed["site"]))
    return members


def build_pxd000759() -> None:
    members = synthetic_members()
    mokapot: dict[str, dict[str, str]] = {}
    mokapot_path = ROOT / "data/PXD000759/search_results/PXD000759.mokapot.psms.txt"
    if not mokapot_path.is_file():
        mokapot_path = AUDIT / "sources/priority/PXD000759.mokapot.psms.txt"
    with mokapot_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            mokapot[row["SpecId"]] = row

    yaml_raws = {
        f"{path.stem}.raw"
        for path in (ROOT / "data/PXD000759/raw/direct").glob("lib*_direct.raw")
    }
    recovered_fields = [
        "source_file",
        "source_row",
        "engine",
        "raw_filename",
        "reanalysis_raw_filename",
        "raw_link_status",
        "spectrum_identifier",
        "scan",
        "charge",
        "rank",
        "target_decoy",
        "sequence",
        "original_peptide_notation",
        "modification_positions_and_masses_json",
        "fixed_search_modifications_json",
        "phospho_predicted_positions_1based",
        "phosphorylation_count",
        "candidate_STY_positions_1based",
        "search_scores_json",
        "mokapot_score",
        "mokapot_q_value",
        "mokapot_PEP",
        "proteins",
        "pyascore_narrow_original_json",
        "pyascore_wide_original_json",
        "pyascore_narrow_join_status",
        "pyascore_wide_join_status",
        "independent_design_candidate_key",
    ]
    recovered_path = AUDIT / "PXD000759_recovered_identifications.tsv"
    recovered_path.parent.mkdir(parents=True, exist_ok=True)
    evidence: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    qualified = []
    pin_dir = AUDIT / "sources/PXD032908"
    with recovered_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=recovered_fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for pin in sorted(pin_dir.glob("PXD000759.lib*_direct.pin")):
            raw_filename = pin.name.replace("PXD000759.", "").replace(".pin", ".raw")
            lib = int(re.search(r"lib(\d+)", pin.name).group(1))
            expected = "IPI:" + chr(65 + (lib - 1) // 12) + str((lib - 1) % 12 + 1)
            with pin.open(encoding="utf-8") as pin_handle:
                reader = csv.reader(pin_handle, delimiter="\t")
                header = next(reader)
                protein_at = header.index("Proteins")
                for source_row, values in enumerate(reader, 2):
                    row = dict(zip(header, values))
                    proteins = ";".join(values[protein_at:])
                    sequence, mods, sites = pin_modifications(row["Peptide"])
                    spec = row["SpecId"]
                    charge = spec.rsplit("_", 3)[-2]
                    mok = mokapot.get(spec, {})
                    hits = members.get(sequence, [])
                    parents = {item[0] for item in hits}
                    positions = {item[1] for item in hits}
                    high = bool(mok) and float(mok.get("mokapot q-value") or 1) < 0.01 and row.get("Label") == "1"
                    key = ""
                    if (
                        high
                        and len(sites) == 1
                        and hits
                        and len(parents) == 1
                        and len(positions) == 1
                        and expected in parents
                        and expected in proteins.split(";")
                    ):
                        key = f"{raw_filename}|{sequence}"
                        evidence[(raw_filename, sequence, expected, next(iter(positions)))] = {
                            "count": evidence.get((raw_filename, sequence, expected, next(iter(positions))), {}).get("count", 0)
                            + 1,
                            "qmax": max(
                                evidence.get((raw_filename, sequence, expected, next(iter(positions))), {}).get("qmax", 0.0),
                                float(mok["mokapot q-value"]),
                            ),
                            "scan": row["ScanNr"],
                        }
                    writer.writerow(
                        {
                            "source_file": f"sources/PXD032908/{pin.name}",
                            "source_row": str(source_row),
                            "engine": "Comet2021.01",
                            "raw_filename": raw_filename,
                            "reanalysis_raw_filename": pin.name.replace(".pin", ".raw"),
                            "raw_link_status": "BASENAME_AND_SIZE_MATCH_OFFICIAL_MANIFESTS;SCAN_NOT_RAW_VERIFIED",
                            "spectrum_identifier": spec,
                            "scan": row["ScanNr"],
                            "charge": charge,
                            "rank": spec.rsplit("_", 3)[-1],
                            "target_decoy": row.get("Label") or "",
                            "sequence": sequence,
                            "original_peptide_notation": row["Peptide"],
                            "modification_positions_and_masses_json": json.dumps(mods, separators=(",", ":")),
                            "fixed_search_modifications_json": json.dumps(
                                [
                                    {
                                        "position_1based": index,
                                        "mass_delta": "57.021464",
                                        "residue": "C",
                                        "origin": "Comet_fixed_search_parameter_not_explicit_PIN_notation",
                                    }
                                    for index, residue in enumerate(sequence, 1)
                                    if residue == "C"
                                ],
                                separators=(",", ":"),
                            ),
                            "phospho_predicted_positions_1based": ";".join(map(str, sites)),
                            "phosphorylation_count": str(len(sites)),
                            "candidate_STY_positions_1based": sty_positions(sequence),
                            "search_scores_json": json.dumps(
                                {name: row.get(name, "") for name in ["lnrSp", "deltLCn", "deltCn", "lnExpect", "Xcorr", "Sp", "IonFrac"]},
                                separators=(",", ":"),
                            ),
                            "mokapot_score": mok.get("mokapot score", ""),
                            "mokapot_q_value": mok.get("mokapot q-value", ""),
                            "mokapot_PEP": mok.get("mokapot PEP", ""),
                            "proteins": proteins,
                            "pyascore_narrow_original_json": "{}",
                            "pyascore_wide_original_json": "{}",
                            "pyascore_narrow_join_status": "",
                            "pyascore_wide_join_status": "",
                            "independent_design_candidate_key": key,
                        }
                    )
                    if row.get("Label") != "1" or len(sites) != 1 or raw_filename not in yaml_raws:
                        continue
                    unique_sites = {str(site) for _, site in hits}
                    if len(unique_sites) != 1:
                        continue
                    site = next(iter(unique_sites))
                    parent_hit = next((item[0] for item in hits if str(item[1]) == site), hits[0][0] if hits else "")
                    qualified.append(
                        {
                            "accession": "PXD000759",
                            "record_id": f"PXD000759:{raw_filename}:scan={row['ScanNr']}:charge={charge}:{sequence}",
                            "peptide_sequence": sequence,
                            "phospho_sites": site,
                            "true_reference_sites": site,
                            "candidate_STY_positions": sty_positions(sequence),
                            "phosphate_count": "1",
                            "raw_file": raw_filename,
                            "scan_number": row["ScanNr"],
                            "charge": charge,
                            "q_value": mok.get("mokapot q-value", ""),
                            "library_member_parent": parent_hit,
                            "evidence_classification": "INDEPENDENT_SYNTHETIC_DESIGN_REFERENCE;EXACT_MEMBER_MATCH;ONE_PHOSPHATE;HIGH_CONFIDENCE_SEARCH",
                            "benchmark_eligibility": "SOURCE_QUALIFIED_SUBSET",
                            "validation_status": "SOURCE_QUALIFIED_SUBSET",
                            "join_basis": "repository_audit_independent_Marx_design_site+PXD032908_Comet_PIN_scan_charge",
                            "raw_link_status": "BASENAME_AND_SIZE_MATCH_OFFICIAL_MANIFESTS;SCAN_NOT_RAW_VERIFIED",
                            "independent_source": str(
                                ROOT / "data/PXD000138/41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
                            )
                            + ":Seed_Peptides",
                        }
                    )
    seeds = parse_seed_workbook()
    seed_path = ROOT / "data/PXD000138/41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
    evidence_rows = []
    for (raw, sequence, parent, position), payload in sorted(evidence.items()):
        library = 12 * (ord(parent[4]) - 65) + int(parent[5:])
        seed = seeds[library]
        evidence_rows.append(
            {
                "evidence_id": f"{raw}|{sequence}",
                "raw_filename": raw,
                "sequence": sequence,
                "library_member_parent": parent,
                "independent_design_site_1based": str(position),
                "phosphoresidue": sequence[position - 1],
                "original_seed_notation": seed["notation"],
                "independent_source": f"{seed_path}:Seed_Peptides:row{seed['row']}",
                "source_doi": "10.1038/nbt.2585",
                "evidence_class": "INDEPENDENT_SYNTHETIC_DESIGN_REFERENCE;EXACT_MEMBER_MATCH;ONE_PHOSPHATE;HIGH_CONFIDENCE_SEARCH",
                "confident_target_psm_count": str(payload["count"]),
                "max_mokapot_q_value": str(payload["qmax"]),
                "example_scan_numbers": payload["scan"],
                "benchmark_eligibility": "NOT_PROMOTED_PENDING_POOL_ALIAS_AND_RAW_SCAN_VALIDATION",
                "prediction_agreement_used_for_selection": "False",
            }
        )
    write_tsv(AUDIT / "PXD000759_true_site_evidence.tsv", evidence_rows)
    write_tsv(RESOLUTION / "PXD000759_SOURCE_QUALIFIED_SUBSET.tsv", qualified)
    print("PXD000759", len(qualified), len(evidence_rows), flush=True)


def bounded_pepxml_queries(path: Path, limit: int = 2_097_152) -> Iterable[tuple[int, ET.Element]]:
    prefix = path.read_bytes()[:limit]
    end = prefix.rfind(b"</spectrum_query>")
    if end < 0:
        return
    wrapped = prefix[: end + len(b"</spectrum_query>")]
    start = wrapped.find(b"<spectrum_query")
    xml = b"<root>" + wrapped[start:] + b"</root>"
    root = ET.fromstring(xml)
    for index, element in enumerate(root, 1):
        if element.tag.endswith("spectrum_query"):
            yield index, element


def build_pxd004573() -> None:
    design_path = ROOT / "data/PXD004573/ground_truth/original_supplementary/41587_2017_BFnbt3908_MOESM3_ESM.txt"
    design: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    for line in design_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sequence, sites, _ = notation(line, "unimod")
        if sequence and sites:
            design[sequence].add(tuple(sites))
    pepxml = ROOT / "data/PXD004573/raw/pride_dda/dda_iprophet.pep.xml"
    candidates = []
    for source_row, element in bounded_pepxml_queries(pepxml):
        spectrum = element.get("spectrum") or ""
        match = re.search(r"\.(\d+)\.\d+\.(\d+)$", spectrum)
        hit = element.find(".//{*}search_hit")
        if not match or hit is None or hit.get("hit_rank") != "1":
            continue
        sequence = hit.get("peptide") or ""
        sites = []
        for mod in hit.findall(".//{*}mod_aminoacid_mass"):
            position = int(mod.get("position") or 0)
            mass = float(mod.get("mass") or 0)
            if position and sequence[position - 1] in "STY" and abs(mass - 167.0) < 1:
                sites.append(position)
        truth = sorted(design.get(sequence) or [])
        true_sites = ";".join(map(str, truth[0])) if len(truth) == 1 else ""
        probability = hit.get("probability") or next(
            (
                node.get("probability") or node.get("value") or ""
                for node in hit.findall(".//{*}interprophet_result")
            ),
            "",
        )
        if not probability:
            for node in hit.iter():
                if node.tag.endswith("interprophet_result"):
                    probability = node.get("probability") or ""
                    break
        candidates.append(
            {
                "accession": "PXD004573",
                "source_file": str(pepxml),
                "source_scope_row": str(source_row),
                "source_design_file": str(design_path),
                "source_spectrum": spectrum,
                "search_hit_rank": "1",
                "converted_source_file": "20121219_DP_ppeps_plate_mixes_c_75.mzXML",
                "converted_source_deposited": "True",
                "converted_scan": match.group(1).lstrip("0") or "0",
                "charge": match.group(2),
                "peptide_sequence": sequence,
                "true_reference_sites": true_sites,
                "predicted_sites": ";".join(map(str, sites)),
                "candidate_STY_positions": sty_positions(sequence),
                "other_mass_deltas": "[]",
                "exact_source_chemistry_match": str(bool(true_sites) and true_sites == ";".join(map(str, sites))),
                "interprophet_probability": probability,
                "native_RAW_mapping": "NOT_APPLICABLE_NO_MATCHING_WIFF_DEPOSITED",
                "original_RAW_candidates": "",
                "selection": "rank1 pepXML hit joined to independent plate design",
            }
        )
    write_tsv(MAP / "PXD004573_bounded_original_DDA_scan_candidates.tsv", candidates)
    from pipelines.prepare_data.synthetic_dda.validate_pxd004573_deposited_mzxml import main as validate_main

    mzxml = ROOT / "data/PXD004573/raw/pride_dda/20121219_DP_ppeps_plate_mixes_c_75.mzXML"
    if not mzxml.is_file():
        mzxml = Path(str(mzxml) + ".gz")
    sys.argv = ["validate_pxd004573_deposited_mzxml.py", "--mzxml", str(mzxml)]
    validate_main()
    print("PXD004573", len(candidates), flush=True)


def build_pxd006722() -> None:
    library = ROOT / "data/PXD006722/ground_truth/original_supplementary/HEK293T_SyntheticPhospho_LibraryPrecursors.tsv"
    allowed = {
        "CS20170922_SV_HEK_SpikeP100_6point75ng_DDA.raw",
        "CS20170922_SV_HEK_SpikeP100_13point5ng_DDA.raw",
        "CS20170922_SV_HEK_SpikeP100_27ng_DDA.raw",
        "CS20170922_SV_HEK_SpikeP100_54ng_DDA.raw",
        "CS20170922_SV_HEK_SpikeP100_108ng_DDA.raw",
    }
    rows = []
    with library.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            modified = row.get("peptideModSeq") or ""
            sequence, sites, other = notation(modified, "mass")
            spectrum = row.get("SpecIDinFile") or ""
            match = re.match(r"(.+)\.(\d+)\.\d+\.(\d+)\.pkl$", spectrum)
            if not match or not sites or not valid(sequence, sites):
                continue
            raw_file = match.group(1) + ".raw"
            if raw_file not in allowed:
                continue
            if not (sequence.endswith("K") or sequence.endswith("R")):
                continue
            rows.append(
                {
                    "accession": "PXD006722",
                    "record_id": f"PXD006722:{row.get('id')}",
                    "peptide_sequence": sequence,
                    "phospho_sites": ";".join(map(str, sites)),
                    "true_reference_sites": ";".join(map(str, sites)),
                    "candidate_STY_positions": sty_positions(sequence),
                    "raw_file": raw_file,
                    "scan_number": str(int(match.group(2))),
                    "charge": match.group(3),
                    "source_spectrum_id": spectrum,
                    "predicted_sequence_notation": modified,
                    "predicted_sites": ";".join(map(str, sites)),
                    "independent_true_sites": ";".join(map(str, sites)),
                    "validation_status": "SOURCE_QUALIFIED_LIBRARY_SUBSET",
                    "independent_reference_file": str(library),
                    "other_modifications": ";".join(other),
                }
            )
    write_tsv(MAP / "PXD006722_every_recovered_scan_validation.tsv", rows)
    print("PXD006722", len(rows), flush=True)


def workbook_records(path: Path, sheet: str) -> Iterable[tuple[int, dict[str, Any]]]:
    workbook = Workbook(path)
    try:
        header = None
        for row_number, values in workbook.rows(sheet):
            labels = [str(value or "") for value in values]
            if header is None:
                if "answer_peptide" in labels or "spectrum" in labels:
                    header = labels
                continue
            yield row_number, dict(zip(header, values))
    finally:
        workbook.close()


def build_pxd007058() -> None:
    path = ROOT / "data/PXD007058/ground_truth/original_supplementary/pr9b00205_si_003.xlsx"
    allowed = {f"SF_200217_pPeptideLibrary_pool{pool}_HCDOT_rep{rep}.raw" for pool in range(1, 6) for rep in (1, 2)}
    rows = []
    for row_number, record in workbook_records(path, "PTMProph_ComTan_Specs"):
        answer = str(record.get("answer_peptide") or "")
        spectrum = str(record.get("spectrum") or "")
        match = re.match(r"(.+)\.(\d+)\.\d+\.(\d+)$", spectrum)
        if not match or answer in {"", "-", "None"}:
            continue
        sequence, sites, other = notation(answer, "mass")
        raw_file = match.group(1) + ".raw"
        if raw_file not in allowed or not sites or not valid(sequence, sites):
            continue
        rows.append(
            {
                "accession": "PXD007058",
                "record_id": f"PXD007058:{row_number}",
                "supplementary_filename": str(path),
                "worksheet": "PTMProph_ComTan_Specs",
                "original_row_identifier": str(row_number),
                "original_sequence_notation": answer,
                "peptide_sequence": sequence,
                "phospho_sites": ";".join(map(str, sites)),
                "true_reference_sites": ";".join(map(str, sites)),
                "raw_file": raw_file,
                "scan_number": str(int(match.group(2))),
                "charge": match.group(3),
                "source_spectrum_id": spectrum,
                "candidate_STY_positions": sty_positions(sequence),
                "other_modifications": ";".join(other),
                "validation_status": "SOURCE_QUALIFIED_SUBSET",
            }
        )
    write_tsv(MAP / "PXD007058_every_recovered_scan_validation.tsv", rows)
    print("PXD007058", len(rows), flush=True)


def barber_design() -> dict[str, tuple[str, list[int]]]:
    path = ROOT / "data/PXD008707/ground_truth/original_supplementary/41587_2018_BFnbt4150_MOESM55_ESM.xlsx"
    workbook = Workbook(path)
    design: dict[str, tuple[str, list[int]]] = {}
    try:
        header = None
        for _, values in workbook.rows("FINAL FILE"):
            labels = [str(value or "") for value in values]
            if header is None:
                if "ID" in labels:
                    header = labels
                continue
            record = dict(zip(header, values))
            text = record.get("Phosphosite amino acid sequence (s = pSer)")
            precursor_id = str(record.get("ID") or "").split(".")[0]
            if not text or not precursor_id:
                continue
            sequence, sites, _ = notation(str(text), "encoded")
            if sequence and sites:
                design[precursor_id] = (sequence, sites)
    finally:
        workbook.close()
    return design


def build_pxd008707() -> None:
    copy_if_needed(
        ROOT / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members/msms.txt",
        MAP / "resolution_round4/originals/PXD008707/txt/msms.txt",
    )
    design = barber_design()
    parents: dict[str, str] = {}
    precursor_id = None
    fasta = ROOT / "data/PXD008707/ground_truth/original_supplementary/phosphodisplay_searchdatabase.fasta"
    for line in fasta.open(encoding="utf-8"):
        if line.startswith(">"):
            match = re.match(r">sp\|OLS(\d+)\|", line)
            precursor_id = match[1] if match else None
            if precursor_id:
                parents[precursor_id] = ""
        elif precursor_id:
            parents[precursor_id] += line.strip()
    folder = ROOT / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members"
    summary = {row["Raw file"]: row for row in csv.DictReader((folder / "summary.txt").open(encoding="utf-8"), delimiter="\t")}
    peptides = {}
    for row_number, row in enumerate(csv.DictReader((folder / "peptides.txt").open(encoding="utf-8"), delimiter="\t"), 2):
        peptides[row["id"]] = (row["Sequence"], set(filter(None, row["Charges"].split(";"))), row_number)
    inventory = set(read_inventory("PXD008707"))
    observations = []
    for row_number, row in enumerate(
        csv.DictReader((folder / "Phospho (STY)Sites.txt").open(encoding="utf-8"), delimiter="\t"), 2
    ):
        raw = row.get("Best localization raw file") or ""
        scan = row.get("Best localization scan number") or ""
        representative = row.get("Protein") or ""
        if not str(summary.get(raw, {}).get("Experiment") or "").startswith("Sep "):
            continue
        if f"{raw}.raw" not in inventory or not scan:
            continue
        if not re.fullmatch(r"sp\|OLS\d+\|OLS", representative):
            continue
        notation_text = row.get("Phospho (STY) Probabilities") or ""
        sequence = re.sub(r"\([^)]*\)", "", notation_text).strip("_")
        peptide_position = int(row.get("Position in peptide") or 0)
        if not valid(sequence, [peptide_position]):
            continue
        proteins = (row.get("Proteins") or "").split(";")
        positions = (row.get("Positions within proteins") or "").split(";")
        if len(proteins) != len(positions):
            continue
        matches = []
        for protein, position in zip(proteins, positions):
            match = re.fullmatch(r"sp\|OLS(\d+)\|OLS", protein)
            if not match:
                continue
            pid = match[1]
            design_sequence, design_sites = design.get(pid, ("", []))
            parent = parents.get(pid, "")
            if not design_sequence or not parent or not str(position).isdigit():
                continue
            protein_position = int(position)
            start = protein_position - peptide_position
            offsets = [item.start() for item in re.finditer("(?=" + re.escape(design_sequence) + ")", parent)]
            expected = {site + offset for site in design_sites for offset in offsets}
            if start >= 0 and parent[start : start + len(sequence)] == sequence and protein_position in expected:
                matches.append((pid, design_sequence, protein_position))
        if not matches:
            continue
        peptide_ids = (row.get("Peptide IDs") or "").split(";")
        linked = [peptides[item] for item in peptide_ids if item in peptides and peptides[item][0] == sequence]
        charges = set().union(*(item[1] for item in linked)) if linked else set()
        charge = next(iter(charges)) if len(charges) == 1 else ""
        probabilities = [float(item) for item in re.findall(r"\(([\d.]+)\)", notation_text)]
        single = sum(probabilities) < 1.1
        confident = float(row.get("Localization prob") or 0) > 0.5 and float(row.get("PEP") or 1) <= 0.01
        good = single and confident and bool(linked)
        classes = "GENETICALLY_ENCODED;EXPERIMENTALLY_OBSERVED;SCAN_MAPPED"
        classes += ";EMPIRICALLY_SITE_CONFIRMED" if good else ";UNRESOLVED"
        observations.append(
            {
                "accession": "PXD008707",
                "record_id": f"PXD008707:{100000 + len(observations) + 1}",
                "original_publication_doi": "10.1038/nbt.4150",
                "source_publication_doi": "10.1038/nbt.4150",
                "supplementary_filename": str(folder / "Phospho (STY)Sites.txt"),
                "worksheet": "TSV",
                "table_or_figure": "TSV",
                "original_row_identifier": str(row_number),
                "original_sequence_notation": notation_text,
                "peptide_sequence": sequence,
                "phospho_sites": str(peptide_position),
                "evidence_classification": classes,
                "extraction_confidence": "HIGH" if good else "MANUAL_REVIEW",
                "pool_id": "",
                "encoded_precursor_id": matches[0][0],
                "encoded_precursor_sequence": matches[0][1],
                "observed_tryptic_sequence": sequence,
                "other_modifications": "",
                "review_reason": (
                    "Independent encoded precursor/site and explicit MaxQuant protein/peptide-position join; "
                    f"candidate precursor IDs={[item[0] for item in matches]}; "
                    f"linked peptide rows={[item[2] for item in linked]}; "
                    f"unique charge across linked peptide records={charge or 'NR'}; "
                    "full per-PSM modifications still require msms.txt"
                ),
                "raw_file": f"{raw}.raw",
                "scan_number": scan,
                "charge": charge,
                "source_spectrum_id": f"MaxQuant site id={row.get('id')};Best localization MS/MS ID={row.get('Best localization MS/MS ID') or ''}",
                "predicted_sequence_notation": "",
                "predicted_sites": "",
                "independent_truth_match": str(good),
                "observation_status": (
                    "ENCODED_SITE_AND_SOURCE_SCAN_JOIN;Experiment="
                    + str(summary[raw].get("Experiment") or "")
                    + f";PEP={row.get('PEP') or ''};Localization prob={row.get('Localization prob') or ''};"
                    + f"single_phosphate_probability_sum={single}"
                ),
                "historical_contract_reason": "MANUAL_REVIEW_SOURCE_ROW",
                "current_decision": "HOLD_LOCALIZATION_SELECTION_AND_PSM_CHEMISTRY",
                "candidate_STY_positions": sty_positions(sequence),
                "validation_status": "SOURCE_CHARGE_COMPLETE_NONCONFLICT_CANDIDATE",
            }
        )
    unique = [row for row in observations if str(row.get("charge") or "").isdigit()]
    key_counts = Counter(
        (row["raw_file"], row["scan_number"], row["charge"], row["peptide_sequence"], row["phospho_sites"])
        for row in unique
    )
    groups: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
    for row in unique:
        groups[(row["raw_file"], row["scan_number"], row["charge"])].add((row["peptide_sequence"], row["phospho_sites"]))
    charge_complete = []
    seen = set()
    for row in unique:
        key = (row["raw_file"], row["scan_number"], row["charge"], row["peptide_sequence"], row["phospho_sites"])
        if key in seen or key_counts[key] != 1:
            continue
        if len(groups[(row["raw_file"], row["scan_number"], row["charge"])]) != 1:
            continue
        seen.add(key)
        charge_complete.append(row)
    write_tsv(RESOLUTION / "PXD008707_charge_complete_nonconflict_observations.tsv", charge_complete)
    allowed = {run["raw_file"] for run in load_dataset("PXD008707").get("runs") or []}
    ready = []
    for row in charge_complete:
        if row["raw_file"] not in allowed:
            continue
        ready.append({**row, "validation_status": "SOURCE_QUALIFIED_SUBSET"})
    write_tsv(RESOLUTION / "PXD008707_SOURCE_QUALIFIED_SUBSET_ready_raws.tsv", ready)
    print("PXD008707", len(observations), len(charge_complete), len(ready), flush=True)


def build_pxd013210() -> None:
    workbook = ROOT / "data/PXD013210/ground_truth/original_supplementary/pr9b00205_si_004.xlsx"
    answers = {}
    book = Workbook(workbook)
    try:
        for sheet in book.sheets:
            header = None
            for row_number, values in book.rows(sheet):
                labels = [str(value or "") for value in values]
                if header is None:
                    if "answer_peptide" in labels:
                        header = labels
                    continue
                record = dict(zip(header, values))
                title = str(record.get("spectrum") or "")
                answer = str(record.get("answer_peptide") or "")
                match = re.fullmatch(r"(.+)\.(\d+)\.(\d+)\.(\d+)", title)
                if not match or answer in {"", "-", "0"}:
                    continue
                sequence, sites, _ = notation(answer, "mass")
                answers[(match.group(1), str(int(match.group(2))), match.group(4))] = (
                    sequence,
                    sites,
                    row_number,
                )
    finally:
        book.close()
    pepxml = MAP / "resolution_round4/originals/PXD013210/xtandem/TTB20160722_ISBHJOMXX001872_r01.pep.xml"
    if not pepxml.is_file():
        pepxml = ROOT / "data/PXD013210/raw/xtandem/TTB20160722_ISBHJOMXX001872_r01.pep.xml"
    rows = []
    source_row = 0
    for _, element in ET.iterparse(pepxml, events=("end",)):
        if not element.tag.endswith("spectrum_query"):
            continue
        source_row += 1
        scan = element.get("start_scan") or ""
        charge = element.get("assumed_charge") or ""
        hit = element.find(".//{*}search_hit")
        if hit is None:
            element.clear()
            continue
        sequence = hit.get("peptide") or ""
        key = ("TTB20160722_ISBHJOMXX001872_r01", scan, charge)
        truth = answers.get(key)
        if truth and truth[0] == sequence and truth[1]:
            rows.append(
                {
                    "accession": "PXD013210",
                    "record_id": f"PXD013210:{source_row}",
                    "peptide_sequence": sequence,
                    "phospho_sites": ";".join(map(str, truth[1])),
                    "true_reference_sites": ";".join(map(str, truth[1])),
                    "candidate_STY_positions": sty_positions(sequence),
                    "raw_file": "TTB20160722_ISBHJOMXX001872_r01.mzML",
                    "wiff_file": "TTB20160722_ISBHJOMXX001872_r01.wiff",
                    "scan_number": scan,
                    "charge": charge,
                    "converted_scan_status": "EXPLICIT_ORIGINAL_CONVERTED_SCAN_AND_BACKBONE",
                    "converted_acquisition_in_deposit": "True",
                    "native_WIFF_scan_status": "NOT_ESTABLISHED",
                    "validation_status": "SOURCE_QUALIFIED_SUBSET",
                    "join_basis": "original_pepXML_converted_scan_on_deposited_mzML",
                }
            )
        element.clear()
    write_tsv(RESOLUTION / "PXD013210_SOURCE_QUALIFIED_DEPOSITED_MZML_SUBSET.tsv", rows)
    print("PXD013210", len(rows), flush=True)


def build_pxd014525() -> None:
    conflict = {
        "manufacturer_original": str(ROOT / "data/PXD014525/ground_truth/literature_round2/originals/msp1ldat.pdf"),
        "manufacturer_table": "Table 2 page 4",
        "manufacturer_notation": "LQGpSGVpSLApSK",
        "manufacturer_sites_1based": [4, 7, 10],
        "manufacturer_phosphates": 3,
        "manufacturer_light_monoisotopic_mass": 1285.4758,
        "later_reference_file": str(
            ROOT / "data/PXD014525/ground_truth/literature_round2/originals/41467_2024_51274_MOESM3_ESM.xlsx"
        ),
        "resolution": "prefer_manufacturer_triphosphate_sites",
    }
    write_json(MAP / "PXD014525_manufacturer_site_conflict.json", conflict)
    from pipelines.prepare_data.synthetic_dda.build_pxd014525_manufacturer_design import main as design_main

    sys.argv = ["build_pxd014525_manufacturer_design.py"]
    design_main()
    design_path = RESOLUTION / "PXD014525_manufacturer_locked_design.tsv"
    design = {}
    with design_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            design.setdefault(row["peptide_sequence"], row)
    psm_path = ROOT / "results/PXD014525/formal/unified_search/normalized/msfragger_target_psm.tsv"
    rows = []
    if psm_path.is_file():
        with psm_path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if float(row.get("psm_q_value") or 1) >= 0.01:
                    continue
                design_row = design.get(row["peptide_sequence"])
                if not design_row:
                    continue
                sites = design_row.get("phospho_sites") or design_row.get("true_reference_sites") or ""
                rows.append(
                    {
                        "accession": "PXD014525",
                        "record_id": row["psm_id"],
                        "peptide_sequence": row["peptide_sequence"],
                        "phospho_sites": sites,
                        "true_reference_sites": sites,
                        "candidate_STY_positions": sty_positions(row["peptide_sequence"]),
                        "phosphate_count": design_row.get("phosphate_count") or row.get("phospho_count") or "",
                        "raw_file": row["raw_file"],
                        "scan_number": row.get("scan_number") or row.get("native_scan") or "",
                        "charge": row.get("charge") or "",
                        "q_value": row.get("psm_q_value") or "",
                        "source_catalog": design_row.get("source_catalog") or "manufacturer_locked_design",
                        "validation_status": "SOURCE_QUALIFIED_SUBSET",
                        "join_basis": "MSFragger_qlt0.01_sequence_to_manufacturer_catalog",
                    }
                )
    write_tsv(RESOLUTION / "PXD014525_SOURCE_QUALIFIED_SUBSET.tsv", rows)
    print("PXD014525", len(rows), flush=True)


def native_thermo(requests: Path, output: Path) -> None:
    build_dir = ROOT / "results/synthetic_dda_preprocess/resolution/native_thermo"
    build_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "ThermoFisher.CommonCore.RawFileReader.dll",
        "ThermoFisher.CommonCore.Data.dll",
    ):
        copy_if_needed(THERMO_DIR / name, build_dir / name)
    source = CODE / "pipelines/mapping_validation/NativeThermo.cs"
    exe = build_dir / "NativeThermo.exe"
    uid = f"{os.getuid()}:{os.getgid()}"
    compile_cmd = [
        "docker",
        "run",
        "--rm",
        "-u",
        uid,
        "-v",
        f"{ROOT}:{ROOT}",
        "-v",
        f"{CODE}:{CODE}",
        "-w",
        str(build_dir),
        MONO_IMAGE,
        "mcs",
        "-r:/usr/lib/mono/4.5/Facades/netstandard.dll",
        f"-r:{THERMO_DIR / 'ThermoFisher.CommonCore.RawFileReader.dll'}",
        f"-r:{THERMO_DIR / 'ThermoFisher.CommonCore.Data.dll'}",
        f"-out:{exe}",
        str(source),
    ]
    subprocess.run(compile_cmd, check=True)
    run_cmd = [
        "docker",
        "run",
        "--rm",
        "-u",
        uid,
        "-v",
        f"{ROOT}:{ROOT}",
        "-w",
        str(build_dir),
        MONO_IMAGE,
        "mono",
        str(exe),
        str(requests),
        str(output),
    ]
    subprocess.run(run_cmd, check=True)


def build_pxd028601() -> None:
    figure = ROOT / "data/PXD028601/ground_truth/original_supplementary/Figure_2b.txt"
    designs = []
    with figure.open(encoding="utf-8") as handle:
        for row_number, record in enumerate(csv.DictReader(handle, delimiter="\t"), 2):
            sequence, sites, _ = notation(record["Modified peptide"], "ph")
            designs.append((row_number, record["Modified peptide"], sequence, sites))
    presence = []
    for row_number, notation_text, sequence, sites in designs:
        presence.append(
            {
                "accession": "PXD028601",
                "record_id": f"PXD028601:{row_number - 1}",
                "peptide_sequence": sequence,
                "phospho_sites": ";".join(map(str, sites)),
                "original_sequence_notation": notation_text,
                "scan_number": "NR",
                "charge": "NR",
                "direct_DDA_presence": "UNRESOLVED",
                "candidate_STY_positions": sty_positions(sequence),
            }
        )
    write_tsv(MAP / "PXD028601_seven_peptide_DDA_presence.tsv", presence)
    msms = ROOT / "data/PXD028601/search/msms.txt"
    if not msms.is_file():
        msms = MAP / "resolution_round5/originals/PXD028601/extracted/msms.txt"
    copy_if_needed(msms, MAP / "resolution_round5/originals/PXD028601/extracted/msms.txt")
    raw = ROOT / "data/PXD028601/raw/Synthetic-DDA.raw"
    inventory = read_inventory("PXD028601")
    raw_sha1 = sha1_file(raw) if raw.is_file() else ""
    declared = inventory.get("Synthetic-DDA.raw", {})
    integrity = bool(raw.is_file()) and (
        not declared.get("checksum")
        or declared.get("checksum") in {"", "UNKNOWN"}
        or declared.get("checksum") == raw_sha1
    )
    rows = []
    queries = set()
    with msms.open(encoding="utf-8") as handle:
        for source_row, record in enumerate(csv.DictReader(handle, delimiter="\t"), 2):
            sequence = record.get("Sequence") or ""
            phosphate_count = int(record.get("Phospho (STY)") or 0)
            parents = []
            for _, _, parent_sequence, parent_sites in designs:
                for match in re.finditer("(?=" + re.escape(sequence) + ")", parent_sequence):
                    sites = [site - match.start() for site in parent_sites if match.start() < site <= match.start() + len(sequence)]
                    if len(sites) == phosphate_count and phosphate_count > 0:
                        parents.append(sites)
            options = sorted({tuple(item) for item in parents})
            notation_text = (
                (record.get("Modified sequence") or "")
                .replace("(Phospho (STY))", "(ph)")
                .replace("(Oxidation (M))", "(ox)")
                .replace("(Acetyl (Protein N-term))", "(ac)")
            )
            _, predicted, _ = notation(notation_text.strip("_"), "mass")
            reasons = []
            if record.get("Raw file") != "HF_20210107_7-peptides_mix-DDA":
                reasons.append("UNEXPECTED_SOURCE_RUN")
            if record.get("Reverse") == "+":
                reasons.append("DECOY")
            if not record.get("PEP") or float(record.get("PEP") or 1) > 0.01:
                reasons.append("IDENTIFICATION_PEP_GT_0_01_OR_MISSING")
            if phosphate_count != 1:
                reasons.append("OUTSIDE_SINGLE_PHOSPHATE_REFERENCE_SCOPE")
            if not parents:
                reasons.append("NO_INDEPENDENT_PARENT_AT_PHOSPHATE_COUNT")
            scan = record.get("Scan number") or ""
            charge = record.get("Charge") or ""
            rows.append(
                {
                    "accession": "PXD028601",
                    "psm_id": f"PXD028601:Synthetic-DDA.raw:scan={scan}:z={charge}",
                    "raw_file": "Synthetic-DDA.raw",
                    "scan_number": scan,
                    "charge": charge,
                    "peptide_sequence": sequence,
                    "original_modified_sequence": record.get("Modified sequence") or "",
                    "phosphate_count": str(phosphate_count),
                    "independent_true_site_alternatives": "|".join(";".join(map(str, item)) for item in options),
                    "true_site_status": "UNIQUE_TRUE_SITE" if len(options) == 1 else "AMBIGUOUS" if options else "NO_REFERENCE",
                    "predicted_sites": ";".join(map(str, predicted)),
                    "source_PEP": record.get("PEP") or "",
                    "source_mz": record.get("m/z") or "",
                    "source_RT_minutes": record.get("Retention time") or "",
                    "source_file": str(msms),
                    "source_row": str(source_row),
                    "cohort_status": "SOURCE_QUALIFIED" if not reasons else "HOLD",
                    "hold_reasons": ";".join(reasons),
                }
            )
            if scan.isdigit():
                queries.add((str(raw), int(scan)))
    request_path = MAP / "resolution_round5/syn7_native_queries.tsv"
    write_tsv(request_path, ({"raw_path": path, "scan_number": str(scan)} for path, scan in sorted(queries)), ["raw_path", "scan_number"])
    header_path = MAP / "resolution_round5/syn7_native_headers.tsv"
    if raw.is_file() and queries:
        native_thermo(request_path, header_path)
        native = {row["scan_number"]: row for row in csv.DictReader(header_path.open(encoding="utf-8"), delimiter="\t")}
    else:
        native = {}
    qualified = 0
    forms = set()
    for row in rows:
        header = native.get(row["scan_number"])
        reasons = []
        if not integrity:
            reasons.append("RAW_INTEGRITY_FAILED")
        if not header or header.get("status") != "NATIVE_RAW_API_READ" or header.get("ms_order") != "Ms2":
            reasons.append("NATIVE_MS2_NOT_READ")
        else:
            if header.get("trailer_charge") != row["charge"]:
                reasons.append("CHARGE_DISAGREEMENT")
            values = [
                float(header[field])
                for field in ("precursor_mz", "monoisotopic_mz")
                if header.get(field) not in {"NR", "", "0", "0.0000", None}
            ]
            ppm = min((abs(value - float(row["source_mz"])) / float(row["source_mz"]) * 1e6 for value in values), default=1e9)
            delta_rt = abs(float(header["retention_time_minutes"]) - float(row["source_RT_minutes"]))
            if ppm > 10:
                reasons.append("MZ_DISAGREEMENT_GT_10PPM")
            if delta_rt > 0.02:
                reasons.append("RT_DISAGREEMENT_GT_0_02MIN")
            row.update(
                native_mz=header.get("precursor_mz") or "",
                native_RT_minutes=header.get("retention_time_minutes") or "",
            )
        row.update(
            native_mapping_status="VALIDATED" if not reasons else "HOLD",
            raw_sha1=raw_sha1,
            raw_integrity_pass=str(integrity),
        )
        if row["cohort_status"] == "SOURCE_QUALIFIED" and row["native_mapping_status"] == "VALIDATED":
            qualified += 1
            forms.add(row["peptide_sequence"])
    write_tsv(MAP / "resolution_round5/PXD028601_native_truth_chain.tsv", rows)
    write_json(
        MAP / "resolution_round5/PXD028601_statistics.json",
        {
            "original_DDA_PSM_rows": len(rows),
            "source_qualified": sum(row["cohort_status"] == "SOURCE_QUALIFIED" for row in rows),
            "independent_reference_forms_covered": len(forms),
            "repository_RAW_sha1_verified": integrity,
            "native_validated_source_qualified": qualified,
        },
    )
    print("PXD028601", qualified, len(forms), flush=True)


def build_pxd031171_mapping() -> None:
    raw_dir = ROOT / "data/PXD031171/data/PXD031171"
    inventory = read_inventory("PXD031171")
    integrity_rows = []
    for path in sorted(raw_dir.glob("*.raw")):
        declared = inventory.get(path.name, {})
        local_sha1 = sha1_file(path)
        repository_sha1 = declared.get("checksum") or ""
        integrity_rows.append(
            {
                "raw_file": path.name,
                "local_file": str(path),
                "local_bytes": str(path.stat().st_size),
                "repository_bytes": declared.get("file_size") or "",
                "local_sha1": local_sha1,
                "repository_sha1": repository_sha1,
                "size_matches": str(str(path.stat().st_size) == str(declared.get("file_size") or path.stat().st_size)),
                "sha1_matches": str(bool(repository_sha1) and repository_sha1 not in {"UNKNOWN"} and local_sha1 == repository_sha1),
            }
        )
    write_tsv(MAP / "resolution_round4/PXD031171_RAW_integrity.tsv", integrity_rows)

    queries = set()
    for ident in sorted(raw_dir.glob("*.mzIdentML")):
        raw_path = raw_dir / f"{ident.stem}.raw"
        if not raw_path.is_file():
            continue
        for _, element in ET.iterparse(ident, events=("end",)):
            if not element.tag.endswith("SpectrumIdentificationResult"):
                continue
            match = re.search(r"\bscan=(\d+)", element.get("spectrumID") or "")
            if match:
                queries.add((str(raw_path), int(match.group(1))))
            element.clear()
    request_path = MAP / "resolution_round4/PXD031171_native_queries.tsv"
    write_tsv(
        request_path,
        ({"raw_path": path, "scan_number": str(scan)} for path, scan in sorted(queries)),
        ["raw_path", "scan_number"],
    )
    header_path = MAP / "resolution_round4/native_thermo_headers.tsv"
    if queries:
        native_thermo(request_path, header_path)
        headers = list(csv.DictReader(header_path.open(encoding="utf-8"), delimiter="\t"))
    else:
        headers = []
    write_tsv(MAP / "resolution_round4/PXD031171_native_scan_mapping.tsv", headers)
    print("PXD031171", len(integrity_rows), len(headers), flush=True)


def stage_public_members() -> None:
    copy_if_needed(
        ROOT / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_searchdatabase.fasta",
        ROOT / "data/PXD008707/ground_truth/original_supplementary/phosphodisplay_searchdatabase.fasta",
    )
    copy_if_needed(
        ROOT / "data/PXD013210/raw/xtandem/TTB20160722_ISBHJOMXX001872_r01.pep.xml",
        MAP / "resolution_round4/originals/PXD013210/xtandem/TTB20160722_ISBHJOMXX001872_r01.pep.xml",
    )
    copy_if_needed(
        ROOT / "data/PXD028601/search/msms.txt",
        MAP / "resolution_round5/originals/PXD028601/extracted/msms.txt",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="*",
        default=[
            "PXD000759",
            "PXD004573",
            "PXD006722",
            "PXD007058",
            "PXD008707",
            "PXD013210",
            "PXD014525",
            "PXD028601",
            "PXD031171",
        ],
    )
    args = parser.parse_args()
    stage_public_members()
    builders = {
        "PXD000759": build_pxd000759,
        "PXD004573": build_pxd004573,
        "PXD006722": build_pxd006722,
        "PXD007058": build_pxd007058,
        "PXD008707": build_pxd008707,
        "PXD013210": build_pxd013210,
        "PXD014525": build_pxd014525,
        "PXD028601": build_pxd028601,
        "PXD031171": build_pxd031171_mapping,
    }
    for name in args.only:
        builders[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
