#!/usr/bin/env python3
"""Prepare the frozen PXD000138 PhosSight pilot without using truth labels."""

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
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = DATA_ROOT
OUT = ROOT / "results/PhosSight/pilot"
DATA = OUT / "data"
AUDIT = OUT / "audit"
TRAINING = OUT / "training"
INFERENCE = OUT / "inference"
REPORTS = OUT / "reports"
LOGS = OUT / "logs"

SPLIT = ROOT / "results/DeepFLR/pilot/data/split_manifest.tsv"
CANDIDATES = ROOT / "results/DeepFLR/pilot/inference/scratch_pxd000138/candidate_manifest.tsv"
PILOT_PSM = ROOT / "results/DeepFLR/pilot/data/pilot_psm.tsv"
ANDROMEDA = ROOT / "data/PXD000138/Andromeda_HCD_library.txt"
MGF = ROOT / "data/PXD000138/converted_49/49.mgf"
RAW = ROOT / "data/PXD000138/49.raw"
PHOSSIGHT = ROOT / "tools/PhosSight/PhosSight-DDA"

VARIABLE_MODS = "1,Oxidation,M,15.994919,1;2,Phospho,S,79.966331,2;3,Phospho,T,79.966331,2;4,Phospho,Y,79.966331,2"
WEIGHTS = {
    "autort_phosphorylation_sty": PHOSSIGHT / "Script/AutoRT/models/ptm_base_model/phosphorylation_sty/model.json",
    "pdeep3_transfer_phos_wb_qe": PHOSSIGHT / "Script/pDeep3/PreTrainedPhosphoModel/transfer-phos-wb-QE.ckpt.index",
    "phosdetect_best_model": PHOSSIGHT / "Script/PhosDetect/model/best_model.pth",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_dirs() -> None:
    for path in (DATA, AUDIT, TRAINING, INFERENCE, REPORTS, LOGS):
        path.mkdir(parents=True, exist_ok=True)


def scan_from_spectrum_id(spectrum_id: str) -> int:
    return int(spectrum_id.rsplit("=", 1)[1])


def parse_mgf(path: Path) -> dict[int, list[str]]:
    blocks: dict[int, list[str]] = {}
    current: list[str] = []
    scan = None
    with path.open() as handle:
        for line in handle:
            if line.startswith("BEGIN IONS"):
                current = [line]
                scan = None
            elif current:
                current.append(line)
                if line.startswith("SCANS="):
                    scan = int(line.split("=", 1)[1].strip())
                if line.startswith("END IONS"):
                    if scan is not None:
                        blocks[scan] = current
                    current = []
    return blocks


def modification_records(sequence: str, candidate_site: int, oxidation_sites: list[int]) -> tuple[str, str, str, str]:
    aa = sequence[candidate_site - 1]
    phospho_name = f"Phospho[{aa}]"
    mods: list[tuple[int, str]] = [(candidate_site, phospho_name)]
    mods.extend((site, "Oxidation[M]") for site in oxidation_sites)
    mods.sort()
    modinfo = ";".join(f"{site},{name}" for site, name in mods)
    numeric = list(sequence)
    numeric[candidate_site - 1] = {"S": "2", "T": "3", "Y": "4"}[aa]
    for site in oxidation_sites:
        numeric[site - 1] = "1"
    numeric_sequence = "".join(numeric)
    detectable = list(sequence)
    detectable[candidate_site - 1] = aa.lower()
    return phospho_name, modinfo, numeric_sequence, "".join(detectable)


def extract_andromeda(scans: set[int]) -> dict[int, dict[str, str]]:
    selected: dict[int, dict[str, str]] = {}
    with ANDROMEDA.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            try:
                scan = int(str(row.get("Scan number") or "-1"))
            except ValueError:
                continue
            if str(row.get("Raw file") or "") == "49" and scan in scans:
                selected[scan] = {key: str(value or "") for key, value in row.items()}
    return selected


def write_subset_mgf(psms: list[dict], blocks: dict[int, list[str]]) -> None:
    subset = DATA / "mgf/49.mgf"
    subset.parent.mkdir(parents=True, exist_ok=True)
    with subset.open("w") as handle:
        for psm in psms:
            scan = int(psm["native_scan"])
            charge = int(float(psm["charge"]))
            for line in blocks[scan]:
                if line.startswith("TITLE="):
                    handle.write(f"TITLE=49.{scan}.{scan}.{charge}\n")
                else:
                    handle.write(line)


def phosphors_xml(psms: list[dict], rows: dict[int, dict[str, str]], blocks: dict[int, list[str]]) -> None:
    phosphors = INFERENCE / "phosphors"
    (phosphors / "input").mkdir(parents=True, exist_ok=True)
    (phosphors / "results").mkdir(parents=True, exist_ok=True)
    txt_rows = []
    root = ET.Element("phosphoRSInput")
    ET.SubElement(root, "MassTolerance", Value="0.02")
    ET.SubElement(root, "Phosphorylation", Symbol="2")
    ET.SubElement(root, "ScoreNeutralLoss", Value="false")
    spectra = ET.SubElement(root, "Spectra")
    for index, psm in enumerate(psms, 1):
        scan = int(psm["native_scan"])
        sequence = psm["peptide_sequence"]
        charge = int(float(psm["charge"]))
        source = rows[scan]
        oxidation_sites = [i + 1 for i, aa in enumerate(sequence) if aa == "M" and "M(ox)" in source["Modified sequence"]]
        engine_sites = []
        modified = source["Modified sequence"].strip("_")
        plain_index = 0
        for match in re.finditer(r"([A-Z])(?:\((ph|ox)\))?", modified):
            plain_index += 1
            if match.group(2) == "ph":
                engine_sites.append(plain_index)
        numeric = list(sequence)
        for site in oxidation_sites:
            numeric[site - 1] = "1"
        for site in engine_sites:
            numeric[site - 1] = "2"
        txt_rows.append({"file": "49", "scan": scan, "charge": charge, "peptide": "".join(numeric)})
        spectrum = ET.SubElement(spectra, "Spectrum", ID=str(index), Name=f"49.{scan}.{scan}.{charge}", PrecursorCharge=str(charge), ActivationTypes="HCD")
        peak_pairs = []
        for line in blocks[scan]:
            if re.match(r"^[0-9]", line):
                bits = line.strip().split()
                if len(bits) >= 2:
                    peak_pairs.append(f"{bits[0]}:{bits[1]}")
        ET.SubElement(spectrum, "Peaks").text = ",".join(peak_pairs)
        identified = ET.SubElement(spectrum, "IdentifiedPhosphorPeptides")
        modification = ["0"] * len(sequence)
        for site in oxidation_sites:
            modification[site - 1] = "1"
        for site in engine_sites:
            modification[site - 1] = "2"
        ET.SubElement(
            identified,
            "Peptide",
            ID=str(index),
            Sequence=sequence,
            ModificationInfo="0." + "".join(modification) + ".0",
        )
    mod_infos = ET.SubElement(root, "ModificationInfos")
    values = [
        ("2", "2:Phospho:Phospho:79.966331:PhosphoLoss:97.976896:STY"),
        ("1", "1:Oxidation:Oxidation:15.994919:null:0:M"),
        ("3", "3:Carbamidomethyl:Carbamidomethyl:57.021464:null:0:C"),
        ("4", "4:TMT:TMT:229.162932:null:0:K"),
        ("5", "5:TMT:TMT:229.162932:null:0:N-term"),
    ]
    for symbol, value in values:
        ET.SubElement(mod_infos, "ModificationInfo", Symbol=symbol, Value=value)
    ET.indent(root)
    ET.ElementTree(root).write(phosphors / "input/49.xml", encoding="utf-8", xml_declaration=True)
    write_tsv(phosphors / "input/49.txt", txt_rows)


def prepare() -> None:
    ensure_dirs()
    split_rows = read_tsv(SPLIT)
    split_by_id = {row["spectrum_id"]: row for row in split_rows}
    frozen_ids = list(split_by_id)
    all_psm = {row["spectrum_id"]: row for row in read_tsv(PILOT_PSM)}
    psms = [dict(all_psm[spectrum_id], **split_by_id[spectrum_id]) for spectrum_id in frozen_ids]
    scans = {int(row["native_scan"]) for row in psms}
    source_rows = extract_andromeda(scans)
    if set(source_rows) != scans:
        raise RuntimeError(f"Andromeda coverage mismatch: expected {sorted(scans)}, found {sorted(source_rows)}")
    blocks = parse_mgf(MGF)
    if not scans.issubset(blocks):
        raise RuntimeError(f"MGF coverage mismatch: missing {sorted(scans - set(blocks))}")

    frozen_rows = []
    for psm in psms:
        scan = int(psm["native_scan"])
        source = source_rows[scan]
        frozen_rows.append(
            {
                **psm,
                "title": f"49.{scan}.{scan}.{int(float(psm['charge']))}",
                "retention_time_min": source["Retention time"],
                "andromeda_modified_sequence": source["Modified sequence"],
                "andromeda_pep": source["PEP"],
                "andromeda_score": source["Score"],
                "truth_used_for_adaptation": "false",
            }
        )
    write_tsv(DATA / "frozen_psm.tsv", frozen_rows)
    shutil.copy2(SPLIT, DATA / "split_manifest.tsv")
    shutil.copy2(CANDIDATES, DATA / "candidate_manifest.tsv")
    write_subset_mgf(psms, blocks)
    raw_dir = DATA / "raw"
    raw_dir.mkdir(exist_ok=True)
    raw_link = raw_dir / "49.raw"
    if not raw_link.exists():
        raw_link.symlink_to(RAW)
    phosphors_xml(psms, source_rows, blocks)

    candidate_rows = []
    for candidate in read_tsv(CANDIDATES):
        psm = next(row for row in frozen_rows if row["spectrum_id"] == candidate["spectrum_id"])
        sequence = psm["peptide_sequence"]
        site = int(candidate["candidate_sites"])
        oxidation_sites = [int(x) for x in re.findall(r"\d+", psm["other_modifications"])]
        phospho_name, modinfo, numeric, detectable = modification_records(sequence, site, oxidation_sites)
        candidate_rows.append(
            {
                **candidate,
                "scan": psm["native_scan"],
                "title": psm["title"],
                "sequence": sequence,
                "charge": psm["charge"],
                "retention_time_min": psm["retention_time_min"],
                "phospho_mod_name": phospho_name,
                "pdeep_modinfo": modinfo,
                "isoform_sequence": numeric,
                "phosdetect_peptide": detectable,
                "split": psm["split"],
            }
        )
    write_tsv(DATA / "candidate_inputs.tsv", candidate_rows)

    auto_rt = [{"x": row["isoform_sequence"], "y": row["retention_time_min"], "index": row["candidate_id"]} for row in candidate_rows]
    write_tsv(DATA / "autort_prediction.tsv", auto_rt, ["x", "y", "index"])
    autort_train = []
    autort_val = []
    for psm in frozen_rows:
        scan = int(psm["native_scan"])
        source = source_rows[scan]
        engine_site = int(re.search(r"([STY])\(ph\)", source["Modified sequence"]).start()) if False else None
        matching = [row for row in candidate_rows if row["spectrum_id"] == psm["spectrum_id"] and row["modified_sequence"] == source["Modified sequence"].replace("(ph)", "(Phospho (STY))").replace("(ox)", "(Oxidation (M))")]
        if not matching:
            # Match by explicit phospho position, independent of display syntax.
            plain_pos = 0
            phospho_pos = None
            for match in re.finditer(r"([A-Z])(?:\((ph|ox)\))?", source["Modified sequence"].strip("_")):
                plain_pos += 1
                if match.group(2) == "ph":
                    phospho_pos = plain_pos
            matching = [row for row in candidate_rows if row["spectrum_id"] == psm["spectrum_id"] and int(row["candidate_sites"]) == phospho_pos]
        record = {"x": matching[0]["isoform_sequence"], "y": psm["retention_time_min"], "evalue": psm["andromeda_score"], "index": psm["title"]}
        (autort_train if psm["split"] == "train" else autort_val).append(record)
    write_tsv(DATA / "autort_train.tsv", autort_train, ["x", "y", "evalue", "index"])
    write_tsv(DATA / "autort_validation.tsv", autort_val, ["x", "y", "evalue", "index"])

    pdeep_prediction = [
        {"peptide": row["sequence"], "modinfo": row["pdeep_modinfo"], "charge": row["charge"], "Spectrum": row["title"], "IsoformSequence": row["isoform_sequence"]}
        for row in candidate_rows
    ]
    write_tsv(DATA / "pdeep3_prediction.tsv", pdeep_prediction)
    for split_name in ("train", "val"):
        rows = []
        for psm in frozen_rows:
            if psm["split"] != split_name:
                continue
            source = source_rows[int(psm["native_scan"])]
            modinfo = []
            position = 0
            for match in re.finditer(r"([A-Z])(?:\((ph|ox)\))?", source["Modified sequence"].strip("_")):
                position += 1
                if match.group(2) == "ph":
                    modinfo.append(f"{position},Phospho[{match.group(1)}]")
                elif match.group(2) == "ox":
                    modinfo.append(f"{position},Oxidation[M]")
            rows.append({"raw_name": "49", "scan": psm["native_scan"], "peptide": psm["peptide_sequence"], "modinfo": ";".join(modinfo) + ";", "charge": psm["charge"]})
        write_tsv(DATA / f"pdeep3_{split_name}.tsv", rows)

    phosdetect = [{"Spectrum": row["title"], "IsoformSequence": row["isoform_sequence"], "peptide": row["phosdetect_peptide"]} for row in candidate_rows]
    write_tsv(DATA / "phosdetect_prediction.tsv", phosdetect)
    label_audit = [
        {"component": "AutoRT", "label": "retention_time", "reliable": "true", "source": "Andromeda Retention time for 49.raw", "train_count": 5, "validation_count": 2, "decision": "minimal real-label training allowed"},
        {"component": "pDeep3", "label": "experimental_ms2", "reliable": "true", "source": "49.raw/49.mgf observed spectra", "train_count": 5, "validation_count": 2, "decision": "fine-tuning and scratch API audit allowed"},
        {"component": "PhosDetect", "label": "detectability_binary", "reliable": "false", "source": "seven detected phosphopeptides provide positives only", "train_count": 0, "validation_count": 0, "decision": "training blocked; official-weight inference only"},
    ]
    write_tsv(AUDIT / "supervision_label_audit.tsv", label_audit)


def audit() -> None:
    ensure_dirs()
    repo = ROOT / "tools/PhosSight"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short"], cwd=repo, text=True, capture_output=True, check=True).stdout.splitlines()
    weights = []
    for name, path in WEIGHTS.items():
        related = [path]
        if path.name.endswith(".index"):
            related = sorted(path.parent.glob(path.name.removesuffix(".index") + "*"))
        if path.name == "model.json":
            related = [path] + sorted(path.parent.glob("model_*.h5"))
        for item in related:
            weights.append({"component": name, "path": str(item.relative_to(ROOT)), "bytes": item.stat().st_size, "sha256": sha256(item)})
    write_tsv(AUDIT / "official_weight_inventory.tsv", weights)
    architecture = {
        "official_commit": commit,
        "official_repo_dirty_files_preserved": dirty,
        "workflow_order": ["search_engine_features", "PhosphoRS", "PGA_FDR", "dataset_construction", "AutoRT", "pDeep3_and_spectral_entropy", "PhosDetect", "DeepRelocalization", "Percolator", "PhosSightResults.txt"],
        "components": {
            "AutoRT": {"official_mode": "transfer learning from phosphorylation_sty ensemble", "scratch_interface": "not exposed: autort.py accepts an omitted -m but ensemble_models immediately opens models_file", "pilot_label": "real Andromeda RT"},
            "pDeep3": {"official_mode": "tune_and_predict from transfer-phos-wb-QE.ckpt", "scratch_interface": "pDeep.cmd.train/model_tf.py can build a random model, but the PhosSight DDA wrapper exposes only transfer tuning and requires psmLabel supervision", "pilot_label": "real experimental MS2; official psmLabel RAW extraction blocked under Linux/Mono for 49.raw"},
            "PhosDetect": {"network": "biGRU_Detect_Improved_V2", "official_mode": "fine-tune best_model.pth then predict", "scratch_interface": "program_train.py without -w is architecturally possible", "pilot_label": "blocked: no reliable negatives"},
            "DeepRelocalization": {"formula": "PhosphoRS score multiplied by normalized RT ratio, spectral entropy, and detectability; 10^(score/10) normalized within spectrum"},
        },
        "environment": {"python": sys.version, "platform": platform.platform()},
    }
    (AUDIT / "architecture_audit.json").write_text(json.dumps(architecture, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "audit", "all"])
    args = parser.parse_args()
    if args.command in ("prepare", "all"):
        prepare()
    if args.command in ("audit", "all"):
        audit()


if __name__ == "__main__":
    main()
