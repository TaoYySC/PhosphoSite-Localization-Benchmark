#!/usr/bin/env python3
"""Prepare strict train/validation/holdout inputs for the DL benchmark tools.

The common MSFragger package contains more PSMs than the frozen localization
benchmark.  This adapter therefore filters every candidate and every observed
ion tensor through ``benchmark_v1/benchmark_psm.tsv`` before constructing the
training products.  Truth is used only to select the annotated training label;
the candidate manifest itself retains every legal site for later inference.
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
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = DATA
BENCHMARK = ROOT / "results/PXD000138/benchmark_v1"
PACKAGE = ROOT / "results/PXD000138/benchmark_inputs/msfragger_primary"
DEFAULT_OUTPUT = ROOT / "results/PXD000138/dl_benchmark_v1"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_sites(value: str) -> list[int]:
    return [int(item) for item in str(value).split(";") if str(item).strip()]


def parse_oxidation(value: str) -> list[int]:
    if not value or value == "[]":
        return []
    records = json.loads(value)
    sites = []
    for record in records:
        if str(record.get("name", "")).lower() != "oxidation":
            raise ValueError(f"unsupported non-phospho modification: {record}")
        sites.append(int(record["position"]))
    return sites


def candidate_decoration(sequence: str, phospho_sites: list[int], oxidation_sites: list[int]) -> list[int]:
    decoration = [0] * len(sequence)
    for position in oxidation_sites:
        if sequence[position - 1] != "M":
            raise ValueError(f"oxidation at non-M position {position}: {sequence}")
        decoration[position - 1] = 2
    for position in phospho_sites:
        if sequence[position - 1] not in "STY":
            raise ValueError(f"phosphorylation at non-STY position {position}: {sequence}")
        if decoration[position - 1] != 0:
            raise ValueError(f"conflicting modification at position {position}: {sequence}")
        decoration[position - 1] = 1
    return decoration


def candidate_id(search_psm_id: str, sites: list[int]) -> str:
    return f"{search_psm_id}|sites={','.join(map(str, sites))}"


def load_run_tensors(package: Path, run_id: str):
    path = package / "native/candidate_ions" / run_id / "candidate_ions.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    benchmark_rows = read_tsv(args.benchmark / "benchmark_psm.tsv")
    common_psms = {
        row["benchmark_psm_id"]: row
        for row in read_tsv(args.package / "common/psm_manifest.tsv")
    }
    common_candidates = read_tsv(args.package / "common/candidate_manifest.tsv")
    candidate_by_psm: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in common_candidates:
        candidate_by_psm[row["benchmark_psm_id"]].append(row)
    candidate_ids_by_psm = {
        key: {row["candidate_id"] for row in rows}
        for key, rows in candidate_by_psm.items()
    }

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidate_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    benchmark_psm_rows: list[dict[str, object]] = []
    deep_records: list[dict[str, object]] = []
    prosit_records: list[dict[str, object]] = []
    phossight_rows: list[dict[str, object]] = []
    run_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]] = {}
    counts = defaultdict(int)

    # Process one RAW run at a time.  Keeping every compressed candidate tensor
    # open made this step unnecessarily memory-heavy on the 96-run package.
    benchmark_rows = sorted(benchmark_rows, key=lambda row: Path(row["raw_file"]).stem)
    current_run = None
    for benchmark in benchmark_rows:
        search_id = benchmark["search_psm_id"]
        if search_id not in common_psms:
            raise RuntimeError(f"benchmark PSM missing from common package: {search_id}")
        common = common_psms[search_id]
        run_id = Path(benchmark["raw_file"]).stem
        candidates = candidate_by_psm.get(search_id, [])
        if not candidates:
            raise RuntimeError(f"no candidates for benchmark PSM: {search_id}")
        truth_sites = parse_sites(benchmark["ground_truth_site"])
        truth_id = candidate_id(search_id, truth_sites)
        if truth_id not in candidate_ids_by_psm[search_id]:
            raise RuntimeError(f"truth candidate missing for {search_id}: {truth_id}")
        oxidation_sites = parse_oxidation(common["other_modifications"])
        sequence = benchmark["peptide_sequence"]
        truth_decoration = candidate_decoration(sequence, truth_sites, oxidation_sites)

        if run_id != current_run:
            run_cache.clear()
            current_run = run_id
        if run_id not in run_cache:
            tensor = load_run_tensors(args.package, run_id)
            tensor_ids = [str(value) for value in tensor["candidate_id"]]
            # Materialize each NPZ member once.  NpzFile re-opens compressed
            # members on every __getitem__ call, which is prohibitive inside
            # the PSM loop.
            run_cache[run_id] = (
                tensor["deepflr_values"],
                tensor["deepflr_offsets"],
                tensor["prosit_values"],
                {value: index for index, value in enumerate(tensor_ids)},
            )
        deep_values, deep_offsets, prosit_values, tensor_index = run_cache[run_id]
        if truth_id not in tensor_index:
            raise RuntimeError(f"truth candidate tensor missing: {truth_id}")
        truth_index = tensor_index[truth_id]
        deep_target = deep_values[
            int(deep_offsets[truth_index]): int(deep_offsets[truth_index + 1])
        ].astype(np.float32)
        prosit_target = prosit_values[truth_index].astype(np.float32)
        if deep_target.shape != (len(sequence) - 1, 36):
            raise RuntimeError(f"unexpected DeepFLR target shape for {search_id}: {deep_target.shape}")
        if prosit_target.shape != (174,):
            raise RuntimeError(f"unexpected Prosit target shape for {search_id}: {prosit_target.shape}")

        split = benchmark["split"]
        split_rows.append(
            {
                "psm_id": benchmark["psm_id"],
                "search_psm_id": search_id,
                "spectrum_id": benchmark["spectrum_id"],
                "entity_id": benchmark["entity_id"],
                "group_id": benchmark["synthetic_family_component"],
                "split": split,
                "truth_site": ";".join(map(str, truth_sites)),
                "truth_status": benchmark["truth_status"],
                "sequence": sequence,
                "charge": benchmark["charge"],
                "candidate_count": len(candidates),
            }
        )
        benchmark_psm_rows.append(
            {
                "psm_id": benchmark["psm_id"],
                "search_psm_id": search_id,
                "spectrum_id": benchmark["spectrum_id"],
                "raw_file": benchmark["raw_file"],
                "run_id": run_id,
                "native_scan": benchmark["scan_number"],
                "peptide_sequence": sequence,
                "charge": benchmark["charge"],
                "precursor_mz": benchmark["precursor_mz"],
                "retention_time_min": float(benchmark["retention_time_seconds"]) / 60.0,
                "candidate_sites": benchmark["candidate_STY_sites"],
                "candidate_count": len(candidates),
                "truth_sites": ";".join(map(str, truth_sites)),
                "truth_status": benchmark["truth_status"],
                "split": split,
                "entity_id": benchmark["entity_id"],
                "synthetic_family_component": benchmark["synthetic_family_component"],
                "oxidation_sites": ";".join(map(str, oxidation_sites)),
            }
        )
        deep_records.append(
            {
                "psm_id": benchmark["psm_id"],
                "search_psm_id": search_id,
                "spectrum_id": benchmark["spectrum_id"],
                "sequence": sequence,
                "decoration": truth_decoration,
                "charge": int(benchmark["charge"]),
                "split": split,
                "target": deep_target,
            }
        )
        prosit_records.append(
            {
                "psm_id": benchmark["psm_id"],
                "search_psm_id": search_id,
                "spectrum_id": benchmark["spectrum_id"],
                "sequence": sequence,
                "modified_sequence": "".join(
                    residue + ("[UNIMOD:35]" if index in oxidation_sites else "")
                    + ("[UNIMOD:21]" if index in truth_sites else "")
                    for index, residue in enumerate(sequence, 1)
                ),
                "charge": int(benchmark["charge"]),
                "split": split,
                "retention_time_min": float(benchmark["retention_time_seconds"]) / 60.0,
                "target": prosit_target,
            }
        )
        for candidate in candidates:
            sites = parse_sites(candidate["candidate_sites"])
            phosdetect_sequence = "".join(
                residue.lower() if index in sites else residue
                for index, residue in enumerate(sequence, 1)
            )
            candidate_rows.append(
                {
                    **candidate,
                    "run_id": run_id,
                    "psm_id": benchmark["psm_id"],
                    "split": split,
                    "truth_sites": ";".join(map(str, truth_sites)),
                    "is_truth": str(sites == truth_sites).lower(),
                    "sequence": sequence,
                }
            )
            phossight_rows.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "psm_id": benchmark["psm_id"],
                    "spectrum_id": benchmark["spectrum_id"],
                    "split": split,
                    "sequence": sequence,
                    "candidate_sites": candidate["candidate_sites"],
                    "modified_sequence_proforma": candidate["modified_sequence_proforma"],
                    "phosdetect_peptide": phosdetect_sequence,
                    "candidate_label": int(sites == truth_sites),
                    "charge": benchmark["charge"],
                }
            )
        counts[split] += 1

    fields = list(benchmark_psm_rows[0])
    write_tsv(output / "benchmark_psm.tsv", benchmark_psm_rows, fields)
    write_tsv(output / "split_manifest.tsv", split_rows, list(split_rows[0]))
    write_tsv(output / "candidate_manifest.tsv", candidate_rows, list(candidate_rows[0]))
    write_tsv(output / "phossight_candidate_manifest.tsv", phossight_rows, list(phossight_rows[0]))

    np.savez(
        output / "deepflr_records.npz",
        psm_id=np.asarray([row["psm_id"] for row in deep_records], dtype=object),
        search_psm_id=np.asarray([row["search_psm_id"] for row in deep_records], dtype=object),
        spectrum_id=np.asarray([row["spectrum_id"] for row in deep_records], dtype=object),
        sequence=np.asarray([row["sequence"] for row in deep_records], dtype=object),
        decoration=np.asarray([row["decoration"] for row in deep_records], dtype=object),
        charge=np.asarray([row["charge"] for row in deep_records], dtype=np.int64),
        split=np.asarray([row["split"] for row in deep_records], dtype=object),
        target=np.asarray([row["target"] for row in deep_records], dtype=object),
    )
    np.savez(
        output / "prosit_records.npz",
        psm_id=np.asarray([row["psm_id"] for row in prosit_records], dtype=object),
        search_psm_id=np.asarray([row["search_psm_id"] for row in prosit_records], dtype=object),
        spectrum_id=np.asarray([row["spectrum_id"] for row in prosit_records], dtype=object),
        sequence=np.asarray([row["sequence"] for row in prosit_records], dtype=object),
        modified_sequence=np.asarray([row["modified_sequence"] for row in prosit_records], dtype=object),
        charge=np.asarray([row["charge"] for row in prosit_records], dtype=np.int64),
        split=np.asarray([row["split"] for row in prosit_records], dtype=object),
        retention_time_min=np.asarray([row["retention_time_min"] for row in prosit_records], dtype=np.float32),
        target=np.asarray([row["target"] for row in prosit_records], dtype=np.float32),
    )
    summary = {
        "status": "passed",
        "source_benchmark_psms": len(benchmark_rows),
        "selected_psms": len(deep_records),
        "selected_candidates": len(candidate_rows),
        "split_psms": dict(counts),
        "split_entities": {
            split: len({row["entity_id"] for row in split_rows if row["split"] == split})
            for split in ("train", "validation", "holdout")
        },
        "deepflr_target": "truth candidate-specific observed 36-channel tensors",
        "prosit_target": "truth candidate-specific observed 174-channel tensors",
        "candidate_generation": "all legal candidates retained; truth used only for labels",
        "source_common_psms": len(common_psms),
    }
    (output / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
