#!/usr/bin/env python3
"""Normalize MSFragger + Percolator output into the shared benchmark layer."""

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
from pathlib import Path
from types import SimpleNamespace

from pipelines.prepare_data.benchmark_inputs.prepare_common import prepare as prepare_common


ROOT = DATA
DEFAULT_UNIFIED = ROOT / "results/PXD000138/formal/unified_search"
DEFAULT_ANDROMEDA = (
    ROOT / "results/PXD000138/benchmark_inputs/andromeda_exploratory"
)
DEFAULT_OUTPUT = ROOT / "results/PXD000138/benchmark_inputs/msfragger_primary"
MODIFICATION_RE = re.compile(
    r"(?P<position>\d+)(?P<residue>[A-Z])\((?P<mass>[-+0-9.]+)\)"
)

SOURCE_FIELDS = [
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
]

ENGINE_PSM_FIELDS = [
    "engine",
    "psm_id",
    "spectrum_id",
    "raw_file",
    "scan_number",
    "charge",
    "sequence",
    "n_phospho",
    "identification_score",
    "identification_pep",
    "identification_qvalue",
    "target_decoy",
    "retention_time",
    "hyperscore",
    "nextscore",
    "expectscore",
    "massdiff",
    "num_matched_ions",
    "tot_num_ions",
]

COMPARISON_FIELDS = [
    "raw_file",
    "scan_number",
    "andromeda_psm_id",
    "msfragger_psm_id",
    "comparison_category",
    "same_sequence",
    "same_charge",
    "same_phospho_count",
    "andromeda_sequence",
    "msfragger_sequence",
    "andromeda_charge",
    "msfragger_charge",
    "andromeda_pep",
    "msfragger_pep",
    "msfragger_qvalue",
]

ELIGIBILITY_FIELDS = SOURCE_FIELDS + ["eligibility_status", "exclusion_reason"]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def parse_modifications(row: dict[str, str]) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    sequence = row["peptide"]
    phospho: list[int] = []
    oxidation: list[int] = []
    for match in MODIFICATION_RE.finditer(row.get("modification_info", "")):
        position = int(match.group("position"))
        residue = match.group("residue")
        mass = float(match.group("mass"))
        if abs(mass - 79.96633) < 0.02:
            if residue not in "STY" or sequence[position - 1] != residue:
                raise ValueError(f"invalid phospho annotation: {row}")
            phospho.append(position)
        elif abs(mass - 15.9949) < 0.02:
            if residue != "M" or sequence[position - 1] != residue:
                raise ValueError(f"invalid oxidation annotation: {row}")
            oxidation.append(position)
        else:
            raise ValueError(f"unsupported MSFragger modification {mass}: {row}")
    tokens = []
    phospho_set = set(phospho)
    oxidation_set = set(oxidation)
    for position, residue in enumerate(sequence, 1):
        tokens.append(residue)
        if position in oxidation_set:
            tokens.append("(ox)")
        if position in phospho_set:
            tokens.append("(ph)")
    return "_" + "".join(tokens) + "_", tuple(phospho), tuple(oxidation)


def psm_id_for(run: str, scan: int, charge: int) -> str:
    return f"{run}.primary.{scan}.{scan}.{charge}_1"


def target_rows(path: Path) -> dict[str, dict[str, str]]:
    return {row["PSMId"]: row for row in read_tsv(path)}


def make_feature_row(
    run: str,
    row: dict[str, str],
    qrow: dict[str, str],
    spectrum_id: str,
    target_decoy: str,
) -> dict[str, object]:
    _, phospho, _ = parse_modifications(row)
    psm_id = psm_id_for(run, int(row["scannum"]), int(row["charge"]))
    return {
        "engine": "MSFragger",
        "psm_id": psm_id,
        "spectrum_id": spectrum_id,
        "raw_file": f"{run}.raw",
        "scan_number": row["scannum"],
        "charge": row["charge"],
        "sequence": row["peptide"],
        "n_phospho": len(phospho),
        "identification_score": qrow["score"],
        "identification_pep": qrow["posterior_error_prob"],
        "identification_qvalue": qrow["q-value"],
        "target_decoy": target_decoy,
        "retention_time": row["retention_time"],
        "hyperscore": row["hyperscore"],
        "nextscore": row["nextscore"],
        "expectscore": row["expectscore"],
        "massdiff": row["massdiff"],
        "num_matched_ions": row["num_matched_ions"],
        "tot_num_ions": row["tot_num_ions"],
    }


def prepare(args: argparse.Namespace) -> dict[str, object]:
    unified = args.unified.resolve()
    output = args.output.resolve()
    formal = unified / "formal/primary"
    spectrum_index_path = unified.parent / "data/spectrum_index.tsv"
    spectrum_rows = read_tsv(spectrum_index_path)
    spectrum_by_key = {
        (row["raw_file"], int(row["scan_number"]), int(row["precursor_charge"])): row
        for row in spectrum_rows
    }
    all_features: list[dict[str, object]] = []
    source_rows_all: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []
    excluded_rows: list[dict[str, object]] = []
    skipped = {"qvalue": 0, "non_phospho": 0, "missing_spectrum": 0, "duplicate": 0}
    seen_source: set[tuple[str, int, int]] = set()
    target = target_rows(formal / "percolator/global/target.psms.tsv")
    decoy = target_rows(formal / "percolator/global/decoy.psms.tsv")
    if set(target) & set(decoy):
        raise ValueError("Percolator target and decoy PSM IDs overlap")

    for tsv_path in sorted(
        (formal / "runs").glob("*.primary.tsv"),
        key=lambda path: int(path.name.split(".", 1)[0]),
    ):
        run = tsv_path.name.split(".", 1)[0]
        rows = read_tsv(tsv_path)
        for row in rows:
            if row.get("hit_rank") != "1":
                continue
            scan = int(row["scannum"])
            charge = int(row["charge"])
            psm_key = (f"{run}.raw", scan, charge)
            psm_id = psm_id_for(run, scan, charge)
            qrow = target.get(psm_id) or decoy.get(psm_id)
            if qrow is None:
                raise ValueError(f"MSFragger PSM absent from Percolator output: {psm_id}")
            target_decoy = "target" if psm_id in target else "decoy"
            spectrum = spectrum_by_key.get(psm_key)
            spectrum_id = spectrum["spectrum_id"] if spectrum else ""
            all_features.append(
                make_feature_row(run, row, qrow, spectrum_id, target_decoy)
            )
            if target_decoy != "target" or float(qrow["q-value"]) >= args.qvalue:
                skipped["qvalue"] += 1
                continue
            modified, phospho, oxidation = parse_modifications(row)
            if not phospho:
                skipped["non_phospho"] += 1
                continue
            if spectrum is None:
                skipped["missing_spectrum"] += 1
                continue
            if psm_key in seen_source:
                skipped["duplicate"] += 1
                continue
            seen_source.add(psm_key)
            sequence = row["peptide"]
            candidate_sites = tuple(
                position
                for position, residue in enumerate(sequence, 1)
                if residue in "STY"
            )
            if len(phospho) > len(candidate_sites):
                raise ValueError(f"phospho count exceeds STY sites: {row}")
            source_row = {
                "psm_id": psm_id,
                "spectrum_id": spectrum["spectrum_id"],
                "raw_file": f"{run}.raw",
                "scan_number": scan,
                "sequence": sequence,
                "modified_sequence": modified,
                "charge": charge,
                "precursor_mz": spectrum["precursor_mz"],
                "phospho_count": len(phospho),
                "candidate_STY_sites": ";".join(map(str, candidate_sites)),
                "candidate_STY_count": len(candidate_sites),
                "candidate_combination_count": math.comb(
                    len(candidate_sites), len(phospho)
                ),
                "fragmentation": "HCD",
                "retention_time": row["retention_time"],
                "search_score": row["hyperscore"],
                "pep": qrow["posterior_error_prob"],
                "psm_qvalue": qrow["q-value"],
                "identification_branch": (
                    f"msfragger_primary_global_qvalue_lt_{args.qvalue:g}"
                ),
                "engine_phosphosites": ";".join(map(str, phospho)),
                "localization_disagreement": "",
            }
            source_rows_all.append(source_row)
            if len(sequence) > 30:
                excluded_rows.append(
                    {
                        **source_row,
                        "eligibility_status": "excluded",
                        "exclusion_reason": "prosit_length_gt_30",
                    }
                )
            else:
                source_rows.append(source_row)

    source_path = output / "source/msfragger_psm_source.tsv"
    write_tsv(
        output / "source/msfragger_psm_source_all_qcontrolled.tsv",
        source_rows_all,
        SOURCE_FIELDS,
    )
    write_tsv(
        output / "audit/six_tool_eligibility_exclusions.tsv",
        excluded_rows,
        ELIGIBILITY_FIELDS,
    )
    write_tsv(source_path, source_rows, SOURCE_FIELDS)
    common_summary = prepare_common(
        SimpleNamespace(
            benchmark=source_path,
            spectrum_index=spectrum_index_path,
            output_dir=output,
            engine="MSFragger",
            cohort="msfragger_primary_global_qvalue_lt_0.01",
        )
    )
    write_tsv(output / "features/engine_psm.tsv", all_features, ENGINE_PSM_FIELDS)
    write_comparison(output, args.andromeda, source_rows_all)
    summary = {
        "status": "passed",
        "qvalue_threshold": args.qvalue,
        "qcontrolled_phospho_psms": len(source_rows_all),
        "six_tool_eligible_psms": len(source_rows),
        "six_tool_excluded_psms": len(excluded_rows),
        "feature_rows": len(all_features),
        "feature_targets": len(target),
        "feature_decoys": len(decoy),
        "skipped": skipped,
        "common_summary": common_summary,
        "truth_used": False,
        "search_localization_used_for_runtime": False,
    }
    (output / "audit/standardization_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (output / "audit/standardization_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def write_comparison(output: Path, andromeda: Path, ms_rows: list[dict[str, object]]) -> None:
    and_rows = read_tsv(andromeda / "common/psm_manifest.tsv")
    and_by_scan = {
        (row["raw_file"], int(row["native_scan"])): row for row in and_rows
    }
    ms_by_scan = {
        (row["raw_file"], int(row["scan_number"])): row for row in ms_rows
    }
    rows = []
    for key in sorted(set(and_by_scan) | set(ms_by_scan), key=lambda item: (int(item[0].split(".")[0]), item[1])):
        a = and_by_scan.get(key)
        m = ms_by_scan.get(key)
        same_sequence = bool(a and m and a["peptide_sequence"] == m["sequence"])
        same_charge = bool(a and m and int(a["charge"]) == int(m["charge"]))
        same_phospho = bool(a and m and int(a["n_phospho"]) == int(m["phospho_count"]))
        if a and m:
            category = "intersection-consensus" if same_sequence and same_charge and same_phospho else "engine-discordant"
        elif a:
            category = "andromeda-only"
        else:
            category = "msfragger-only"
        rows.append(
            {
                "raw_file": key[0],
                "scan_number": key[1],
                "andromeda_psm_id": a["benchmark_psm_id"] if a else "",
                "msfragger_psm_id": m["psm_id"] if m else "",
                "comparison_category": category,
                "same_sequence": same_sequence,
                "same_charge": same_charge,
                "same_phospho_count": same_phospho,
                "andromeda_sequence": a["peptide_sequence"] if a else "",
                "msfragger_sequence": m["sequence"] if m else "",
                "andromeda_charge": a["charge"] if a else "",
                "msfragger_charge": m["charge"] if m else "",
                "andromeda_pep": a["identification_pep"] if a else "",
                "msfragger_pep": m["pep"] if m else "",
                "msfragger_qvalue": m["psm_qvalue"] if m else "",
            }
        )
    write_tsv(output / "audit/engine_comparison.tsv", rows, COMPARISON_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unified", type=Path, default=DEFAULT_UNIFIED)
    parser.add_argument("--andromeda", type=Path, default=DEFAULT_ANDROMEDA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--qvalue", type=float, default=0.01)
    summary = prepare(parser.parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
