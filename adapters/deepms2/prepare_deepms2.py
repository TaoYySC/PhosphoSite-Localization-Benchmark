#!/usr/bin/env python3
"""Prepare truth-blind DeepMS2-phospho PSM and MGF inputs."""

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
import math
from pathlib import Path

import pandas as pd


ROOT = DATA


def parse_positions(value: object) -> list[int]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    return [int(part) for part in text.split(";") if part] if text else []


def decorated_peptide(row: pd.Series) -> str:
    phospho_site = parse_positions(row["candidate_sites"])[0]
    oxidation_sites = {
        int(part[1:].split(":", 1)[0])
        for part in str(row["modifications"]).split(";")
        if part.startswith("M") and ":Oxidation" in part
    }
    result: list[str] = []
    for position, residue in enumerate(row["sequence"], start=1):
        result.append(residue)
        if position == phospho_site:
            result.append("*")
        if position in oxidation_sites:
            result.append("@")
    return "".join(result)


def mgf_source(dataset: str, raw_file: str) -> Path:
    stem = Path(raw_file).stem
    if dataset == "PXD023665":
        return ROOT / f"results/PXD023665/preprocessing/spectra/{stem}/{stem}.mgf"
    return ROOT / f"results/{dataset}/formal/spectra/{stem}/{stem}.mgf"


def write_filtered_mgf(data: pd.DataFrame, output_dir: Path, dataset: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for raw_file, run_data in data.groupby("raw_file", sort=True):
        stem = Path(raw_file).stem
        charge_by_scan = dict(zip(run_data["scan"].astype(int), run_data["charge"].astype(int)))
        requested = set(charge_by_scan)
        found: set[int] = set()
        source = mgf_source(dataset, raw_file)
        target = output_dir / f"{stem}.mgf"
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
                                writer.write(
                                    f"TITLE={stem}.{scan}.{scan}.{charge} benchmark_adapter\n"
                                )
                            else:
                                writer.write(block_line)
                        found.add(scan)
                    in_block = False
                    block = []
                    scan = None
        missing = requested - found
        if missing:
            raise ValueError(f"Missing {len(missing)} requested spectra in {source}")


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
        "--output-root", type=Path, default=ROOT / "results/three_methods_reproduction"
    )
    parser.add_argument("--common-root", type=Path, default=ROOT / "benchmark_input")
    args = parser.parse_args()

    common = pd.read_csv(args.common_root / args.dataset / "common_psms.tsv", sep="\t")
    sty_count = common["sequence"].str.count("[STY]")
    common["supported"] = (
        common["phospho_count"].eq(1)
        & common["charge"].isin([2, 3])
        & sty_count.ge(2)
    )
    common["failure_reason"] = ""
    common.loc[common["phospho_count"].ne(1), "failure_reason"] = "multiple_phosphorylations"
    common.loc[~common["charge"].isin([2, 3]), "failure_reason"] = "unsupported_charge"
    common.loc[sty_count.lt(2), "failure_reason"] = "fewer_than_two_candidate_sty"

    supported = common.loc[common["supported"]].copy()
    if args.variant == "pilot":
        pool = supported.loc[supported["raw_file"].eq("64.raw")].copy()
        pool["has_oxidation"] = pool["modifications"].fillna("").str.len().gt(0)
        pool = pool.sort_values(["has_oxidation", "psm_id"], ascending=[False, True])
        supported = pd.concat(
            [pool.loc[pool["charge"].eq(charge)].head(100) for charge in (2, 3)],
            ignore_index=True,
        ).drop(columns="has_oxidation")
        if len(supported) != 200:
            raise ValueError(f"Pilot selection produced {len(supported)} PSMs")

    work = args.output_root / f"DeepMS2-phospho/{args.dataset}/{args.variant}"
    (work / "msp").mkdir(parents=True, exist_ok=True)
    write_filtered_mgf(supported, work / "mgf", args.dataset)
    mgf_bridge = work / "msp" / "mgf"
    if not mgf_bridge.exists() and not mgf_bridge.is_symlink():
        mgf_bridge.symlink_to(Path("../mgf"))

    psm = pd.DataFrame(
        {
            "file": supported["raw_file"].map(lambda value: Path(value).stem),
            "scan": supported["scan"].astype(int),
            "charge": supported["charge"].astype(int),
            "peptide": supported.apply(decorated_peptide, axis=1),
        }
    )
    psm.to_csv(work / f"{args.dataset}.{args.variant}.psm.csv", index=False)

    mapping = supported[["psm_id", "raw_file", "scan", "charge", "candidate_sites"]].copy()
    mapping["spectrum"] = mapping.apply(
        lambda row: f"{Path(row['raw_file']).stem}.{int(row['scan'])}.{int(row['scan'])}",
        axis=1,
    )
    mapping.to_csv(work / "psm_map.tsv", sep="\t", index=False)
    common[["psm_id", "supported", "failure_reason"]].to_csv(
        work / "support_status.tsv", sep="\t", index=False
    )
    print(f"locked_psms={len(common)}")
    print(f"official_supported={int(common['supported'].sum())}")
    print(f"selected_psms={len(supported)}")
    print(f"work={work}")


if __name__ == "__main__":
    main()
