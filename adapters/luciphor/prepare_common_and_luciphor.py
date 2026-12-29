#!/usr/bin/env python3
"""Prepare truth-blind common PSM and LuciPHOr2 TSV/config inputs."""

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
import json
import math
import os
from pathlib import Path

import pandas as pd


ROOT = DATA
PHOSPHO_MASS = {"S": 166.998361, "T": 181.014011, "Y": 243.029661}
OXIDIZED_M_MASS = 147.035405


def parse_positions(value: object) -> list[int]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [int(part) for part in text.split(";") if part]


def load_locked_psms(dataset: str, pxd000138_scope: str = "holdout") -> pd.DataFrame:
    if dataset == "PXD000138":
        path = ROOT / "results/PXD000138/dl_benchmark_v1/benchmark_psm.tsv"
        columns = [
            "psm_id", "search_psm_id", "raw_file", "run_id", "native_scan", "peptide_sequence",
            "charge", "candidate_sites", "oxidation_sites", "split",
        ]
        data = pd.read_csv(path, sep="\t", usecols=columns)
        if pxd000138_scope == "holdout":
            data = data.loc[data["split"].eq("holdout")].copy()
        elif pxd000138_scope == "remaining":
            data = data.loc[~data["split"].eq("holdout")].copy()
        elif pxd000138_scope != "all":
            raise ValueError(f"Unsupported PXD000138 scope: {pxd000138_scope}")
        data["phospho_count"] = 1
    elif dataset == "PXD031171":
        path = ROOT / (
            "results/PXD031171/strict_frozen_zero_shot_fullcohort_v1/"
            "inference/benchmark_psm.tsv"
        )
        columns = [
            "psm_id", "search_psm_id", "raw_file", "run_id", "native_scan", "peptide_sequence",
            "charge", "candidate_sites", "oxidation_sites", "n_phospho",
        ]
        data = pd.read_csv(path, sep="\t", usecols=columns)
        data["phospho_count"] = data.pop("n_phospho")
    elif dataset == "PXD023665":
        package = ROOT / "results/PXD023665/benchmark_inputs/published_maxquant_candidates"
        path = package / "common/psm_manifest.tsv"
        data = pd.read_csv(path, sep="\t").rename(columns={
            "benchmark_psm_id": "psm_id",
            "native_scan": "scan",
            "peptide_sequence": "sequence",
            "n_phospho": "phospho_count",
        })
        data["search_psm_id"] = data["psm_id"]
        data["run_id"] = data["raw_file"].map(lambda value: Path(value).stem)
        data["oxidation_sites"] = data["other_modifications"].map(
            lambda value: ";".join(
                str(int(item["position"]))
                for item in json.loads(value)
                if item["name"] == "Oxidation"
            )
        )
        evidence = pd.read_csv(
            package / "audit/engine_localization.tsv",
            sep="\t",
            usecols=["benchmark_psm_id", "engine_phosphosites"],
        ).rename(columns={
            "benchmark_psm_id": "psm_id",
            "engine_phosphosites": "initial_phosphosites",
        })
        data = data.merge(evidence, on="psm_id", validate="one_to_one")
        data["selection_score"] = 1.0 - pd.to_numeric(
            data["identification_pep"], errors="coerce"
        ).fillna(0.0).clip(0.0, 1.0)
        data["modifications"] = data["oxidation_sites"].apply(
            lambda value: ";".join(f"M{position}:Oxidation" for position in parse_positions(value))
        )
        if data["psm_id"].duplicated().any():
            raise ValueError(f"Duplicate psm_id values in {dataset}")
        return data
    elif dataset in {"PXD028601", "PXD006722", "PXD007058", "PXD004573", "PXD008707", "PXD013210", "PXD014525", "PXD000759"}:
        path = ROOT / f"results/{dataset}/dl_benchmark_v1/benchmark_psm.tsv"
        columns = [
            "psm_id", "search_psm_id", "raw_file", "run_id", "native_scan", "peptide_sequence",
            "charge", "candidate_sites", "oxidation_sites",
        ]
        data = pd.read_csv(path, sep="\t", usecols=columns)
        data["phospho_count"] = 1
        data["scan"] = data["native_scan"].astype(int)
        data["sequence"] = data["peptide_sequence"].astype(str)
        data["modifications"] = data["oxidation_sites"].apply(
            lambda value: ";".join(f"M{position}:Oxidation" for position in parse_positions(value))
        )
        # No engine localization audit yet — placeholder initial sites = first candidate.
        data["initial_phosphosites"] = data["candidate_sites"].map(
            lambda value: str(value).split(";")[0] if str(value).strip() else ""
        )
        data["selection_score"] = 1.0
        if data["psm_id"].duplicated().any():
            raise ValueError(f"Duplicate psm_id values in {dataset}")
        return data
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if data["psm_id"].duplicated().any():
        raise ValueError(f"Duplicate psm_id values in {dataset}")
    data["scan"] = data["native_scan"].astype(int)
    data["sequence"] = data["peptide_sequence"].astype(str)
    data["modifications"] = data["oxidation_sites"].apply(
        lambda value: ";".join(f"M{position}:Oxidation" for position in parse_positions(value))
    )
    return add_search_evidence(data, dataset)


def add_search_evidence(data: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Attach search-engine localization and confidence without reading benchmark truth."""
    if dataset == "PXD000138":
        audit_path = ROOT / (
            "results/PXD000138/benchmark_inputs/msfragger_primary/audit/engine_localization.tsv"
        )
        scores_path = ROOT / (
            "results/PXD000138/benchmark_inputs/msfragger_primary/common/psm_manifest.tsv"
        )
        audit = pd.read_csv(
            audit_path,
            sep="\t",
            usecols=["benchmark_psm_id", "engine_phosphosites"],
        )
        scores = pd.read_csv(
            scores_path,
            sep="\t",
            usecols=["benchmark_psm_id", "identification_pep"],
        )
        evidence = audit.merge(scores, on="benchmark_psm_id", validate="one_to_one")
        evidence["selection_score"] = (1.0 - evidence["identification_pep"]).clip(0.0, 1.0)
    else:
        audit_path = ROOT / (
            "results/PXD031171/benchmark_inputs/published_comet_lda/audit/engine_localization.tsv"
        )
        audit = pd.read_csv(
            audit_path,
            sep="\t",
            usecols=["benchmark_psm_id", "engine_phosphosites"],
        )
        evidence = audit
        evidence["selection_score"] = 1.0

    evidence = evidence.rename(columns={"engine_phosphosites": "initial_phosphosites"})
    merged = data.merge(
        evidence[["benchmark_psm_id", "initial_phosphosites", "selection_score"]],
        left_on="search_psm_id",
        right_on="benchmark_psm_id",
        how="left",
        validate="one_to_one",
    ).drop(columns="benchmark_psm_id")
    if merged[["initial_phosphosites", "selection_score"]].isna().any().any():
        raise ValueError(f"Missing search evidence for {dataset}")
    return merged


def spectrum_source(dataset: str, raw_file: str) -> Path:
    stem = Path(raw_file).stem
    synthetic = {
        "PXD000138", "PXD031171", "PXD028601", "PXD006722", "PXD007058",
        "PXD004573", "PXD008707", "PXD013210", "PXD014525", "PXD000759",
    }
    if dataset in synthetic:
        return ROOT / f"results/{dataset}/formal/spectra/{stem}/{stem}.mzML"
    raise ValueError(f"Unsupported dataset for mzML: {dataset}")


def mgf_source(dataset: str, raw_file: str) -> Path:
    stem = Path(raw_file).stem
    if dataset == "PXD023665":
        return ROOT / f"results/PXD023665/preprocessing/spectra/{stem}/{stem}.mgf"
    synthetic = {
        "PXD000138", "PXD031171", "PXD028601", "PXD006722", "PXD007058",
        "PXD004573", "PXD008707", "PXD013210", "PXD014525", "PXD000759",
    }
    if dataset in synthetic:
        return ROOT / f"results/{dataset}/formal/spectra/{stem}/{stem}.mgf"
    raise ValueError(f"Unsupported dataset for MGF: {dataset}")


def write_common(data: pd.DataFrame, dataset: str, common_root: Path) -> Path:
    output_dir = common_root / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "common_psms.tsv"
    columns = [
        "psm_id", "raw_file", "scan", "charge", "sequence", "phospho_count",
        "candidate_sites", "modifications",
    ]
    data.to_csv(path, sep="\t", index=False, columns=columns)
    return path


def choose_pilot(data: pd.DataFrame) -> pd.DataFrame:
    run = "64.raw"
    selected = data.loc[data["raw_file"].eq(run)].sort_values(
        ["selection_score", "psm_id"], ascending=[False, True]
    )
    selected = pd.concat(
        [selected.loc[selected["charge"].eq(charge)].head(100) for charge in (2, 3)],
        ignore_index=True,
    )
    if len(selected) != 200:
        raise ValueError(f"Pilot selection produced {len(selected)} PSMs instead of 200")
    return selected


def luciphor_mod_string(row: pd.Series) -> str:
    sequence = row["sequence"]
    candidate_sites = parse_positions(row["candidate_sites"])
    initial_sites = parse_positions(row["initial_phosphosites"])
    phospho_count = int(row["phospho_count"])
    if len(candidate_sites) < phospho_count:
        raise ValueError(f"Insufficient candidates for {row['psm_id']}")

    mods: list[str] = []
    if len(initial_sites) != phospho_count or not set(initial_sites).issubset(candidate_sites):
        raise ValueError(f"Invalid search-engine localization for {row['psm_id']}")
    for position in initial_sites:
        residue = sequence[position - 1]
        if residue not in PHOSPHO_MASS:
            raise ValueError(f"Candidate position {position} is not STY in {row['psm_id']}")
        mods.append(f"{position - 1}={PHOSPHO_MASS[residue]:.6f}")
    for position in parse_positions(row["oxidation_sites"]):
        if sequence[position - 1] != "M":
            raise ValueError(f"Oxidation position {position} is not M in {row['psm_id']}")
        mods.append(f"{position - 1}={OXIDIZED_M_MASS:.6f}")
    return ",".join(mods)


def ensure_spectrum_links(data: pd.DataFrame, spectrum_dir: Path, dataset: str) -> None:
    spectrum_dir.mkdir(parents=True, exist_ok=True)
    for raw_file in sorted(data["raw_file"].unique()):
        source = spectrum_source(dataset, raw_file)
        if not source.is_file():
            raise FileNotFoundError(source)
        target = spectrum_dir / f"{Path(raw_file).stem}.mzML"
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace existing spectrum link: {target}")
        target.symlink_to(source)


def write_luciphor_mgf(data: pd.DataFrame, spectrum_dir: Path, dataset: str) -> None:
    """Write scan-filtered MGF files with the file.scan.scan TITLE LuciPHOr2 parses."""
    spectrum_dir.mkdir(parents=True, exist_ok=True)
    for raw_file, run_data in data.groupby("raw_file", sort=True):
        stem = Path(raw_file).stem
        charge_by_scan = dict(zip(run_data["scan"].astype(int), run_data["charge"].astype(int)))
        requested = set(charge_by_scan)
        source = mgf_source(dataset, raw_file)
        if not source.is_file():
            raise FileNotFoundError(source)
        target = spectrum_dir / f"{stem}.mgf"

        found: set[int] = set()
        in_block = False
        block: list[str] = []
        scan: int | None = None
        with source.open("r", encoding="utf-8", errors="replace") as reader, target.open(
            "w", encoding="utf-8"
        ) as writer:
            for line in reader:
                if line.startswith("BEGIN IONS"):
                    in_block = True
                    block = [line]
                    scan = None
                    continue
                if not in_block:
                    continue
                block.append(line)
                if line.startswith("SCANS="):
                    scan = int(line.split("=", 1)[1].strip())
                elif line.startswith("END IONS"):
                    if scan in requested:
                        charge = charge_by_scan[scan]
                        for block_line in block:
                            if block_line.startswith("TITLE="):
                                writer.write(f"TITLE={stem}.{scan}.{scan}.{charge}\n")
                            else:
                                writer.write(block_line)
                        found.add(scan)
                    in_block = False
                    block = []
                    scan = None
        missing = requested - found
        if missing:
            example = ",".join(str(value) for value in sorted(missing)[:10])
            raise ValueError(f"Missing {len(missing)} scans from {source}: {example}")


def write_luciphor(
    data: pd.DataFrame, dataset: str, variant: str, output_root: Path
) -> Path:
    output_dir = output_root / f"LuciPHOr2/{dataset}/{variant}"
    output_dir.mkdir(parents=True, exist_ok=True)
    spectrum_dir = output_dir / "spectra"
    write_luciphor_mgf(data, spectrum_dir, dataset)

    luciphor = pd.DataFrame(
        {
            "source_file": data["raw_file"].map(lambda value: f"{Path(value).stem}.mgf"),
            "scan": data["scan"].astype(int),
            "charge": data["charge"].astype(int),
            "selection_score": data["selection_score"],
            "peptide": data["sequence"],
            "modifications": data.apply(luciphor_mod_string, axis=1),
        }
    )
    input_path = output_dir / "luciphor_input.tsv"
    luciphor.to_csv(input_path, sep="\t", header=False, index=False)

    mapping = data[["psm_id", "raw_file", "scan", "charge"]].copy()
    mapping["specId"] = mapping.apply(
        lambda row: (
            f"{Path(row['raw_file']).stem}.{int(row['scan'])}."
            f"{int(row['scan'])}.{int(row['charge'])}"
        ),
        axis=1,
    )
    mapping.to_csv(output_dir / "psm_map.tsv", sep="\t", index=False)

    result_path = output_dir / "luciphor_results.tsv"
    min_model = 20 if variant == "pilot" else 50
    max_charge = int(data["charge"].max())
    config = f"""# Generated from the official LuciPHOr2 template.
SPECTRUM_PATH = {spectrum_dir}
SPECTRUM_SUFFIX = MGF
INPUT_DATA = {input_path}
INPUT_TYPE = 1
ALGORITHM = 1
TSV_HEADER = 0
MS2_TOL = 0.02
MS2_TOL_UNITS = 0
MIN_MZ = 150.0
OUTPUT_FILE = {result_path}
WRITE_MATCHED_PEAKS_FILE = 0
FIXED_MOD = C 57.021464
VAR_MOD = M 15.994915
TARGET_MOD = S 79.966331
TARGET_MOD = T 79.966331
TARGET_MOD = Y 79.966331
NL = sty -H3PO4 -97.97690
DECOY_MASS = 79.966331
DECOY_NL = X -H3PO4 -97.97690
MAX_CHARGE_STATE = {max_charge}
MAX_PEP_LEN = 40
MAX_NUM_PERM = 16384
SELECTION_METHOD = 0
MODELING_SCORE_THRESHOLD = 0.95
SCORING_THRESHOLD = 0
MIN_NUM_PSMS_MODEL = {min_model}
MOD_PEP_REP = 0
NUM_THREADS = 8
RUN_MODE = 0
DEBUG_MODE = 0
"""
    config_path = output_dir / "luciphor2.cfg"
    config_path.write_text(config, encoding="utf-8")
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[
            "PXD000138", "PXD031171", "PXD023665", "PXD028601", "PXD006722", "PXD007058",
            "PXD004573", "PXD008707", "PXD013210", "PXD014525", "PXD000759",
        ],
        required=True,
    )
    parser.add_argument(
        "--variant", choices=["pilot", "full", "supplement", "fullcohort"], default="full"
    )
    parser.add_argument(
        "--pxd000138-scope", choices=["holdout", "remaining", "all"], default="holdout"
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "results/three_methods_reproduction"
    )
    parser.add_argument("--common-root", type=Path, default=ROOT / "benchmark_input")
    parser.add_argument("--common-only", action="store_true")
    args = parser.parse_args()

    if args.dataset != "PXD000138" and args.pxd000138_scope != "holdout":
        parser.error("--pxd000138-scope is only valid for PXD000138")
    data = load_locked_psms(args.dataset, args.pxd000138_scope)
    common_path = write_common(data, args.dataset, args.common_root)
    if args.common_only:
        print(f"common_psms={common_path}")
        print(f"locked_psms={len(data)}")
        return
    selected = choose_pilot(data) if args.variant == "pilot" else data
    config_path = write_luciphor(selected, args.dataset, args.variant, args.output_root)
    print(f"common_psms={common_path}")
    print(f"locked_psms={len(data)}")
    print(f"luciphor_psms={len(selected)}")
    print(f"config={config_path}")


if __name__ == "__main__":
    main()
