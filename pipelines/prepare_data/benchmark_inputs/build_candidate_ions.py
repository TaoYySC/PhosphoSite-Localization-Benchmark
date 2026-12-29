#!/usr/bin/env python3
"""Match experimental MGF peaks to every candidate-isomer ion coordinate."""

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
from pathlib import Path

import numpy as np

from adapters.deepflr.common import (
    ION_SCHEMA,
    MODIFICATION_MASS,
    PROTON_MASS,
    RESIDUE_MASS,
    WATER_MASS,
)


ROOT = DATA
DEFAULT_PACKAGE = ROOT / "results/PXD000138/benchmark_inputs/andromeda_exploratory"
PROSIT_LENGTH = 30
PROSIT_CHANNELS = 174
LOSS_MASSES = {
    "": 0.0,
    "n": 17.026549,
    "o": 18.010565,
    "p": 97.976897,
    "np": 115.003446,
    "op": 115.987462,
    "2p": 195.953794,
    "n2p": 212.980343,
    "o2p": 213.964359,
}

QC_FIELDS = [
    "run_id",
    "candidate_id",
    "spectrum_id",
    "peptide_length",
    "precursor_charge",
    "peak_count",
    "deepflr_valid_channels",
    "deepflr_matched_channels",
    "prosit_valid_channels",
    "prosit_matched_channels",
    "status",
    "reason_code",
]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_sites(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in str(value).split(";") if item)


def oxidation_sites(value: str) -> tuple[int, ...]:
    if not value:
        return ()
    records = json.loads(value)
    result = []
    for record in records:
        if str(record["name"]).lower() not in {"oxidation", "oxidation[m]"}:
            raise ValueError(f"unsupported modification: {record}")
        result.append(int(record["position"]))
    return tuple(result)


def parse_mgf(path: Path, requested_scans: set[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    spectra = {}
    in_block = False
    scan = None
    mz_values = []
    intensity_values = []
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == "BEGIN IONS":
                in_block = True
                scan = None
                mz_values = []
                intensity_values = []
                continue
            if not in_block:
                continue
            if line.startswith("SCANS="):
                scan = int(line.split("=", 1)[1])
            elif line == "END IONS":
                if scan in requested_scans:
                    if scan in spectra:
                        raise ValueError(f"duplicate MGF scan {scan}")
                    mz = np.asarray(mz_values, dtype=np.float64)
                    intensity = np.asarray(intensity_values, dtype=np.float32)
                    order = np.argsort(mz)
                    spectra[scan] = (mz[order], intensity[order])
                in_block = False
            elif line and line[0].isdigit():
                values = line.split()
                if len(values) >= 2:
                    mz_values.append(float(values[0]))
                    intensity_values.append(float(values[1]))
    return spectra


def candidate_decoration(
    sequence: str, phospho_sites: tuple[int, ...], oxidation: tuple[int, ...]
) -> np.ndarray:
    decoration = np.zeros(len(sequence), dtype=np.int8)
    for position in oxidation:
        if sequence[position - 1] != "M":
            raise ValueError(f"oxidation at non-M position {position}")
        decoration[position - 1] = 2
    for position in phospho_sites:
        if sequence[position - 1] not in "STY":
            raise ValueError(f"phosphorylation at non-STY position {position}")
        if decoration[position - 1] != 0:
            raise ValueError(f"conflicting modification at position {position}")
        decoration[position - 1] = 1
    return decoration


def residue_prefix_masses(sequence: str, decoration: np.ndarray) -> np.ndarray:
    values = np.asarray(
        [
            RESIDUE_MASS[residue] + MODIFICATION_MASS[int(modification)]
            for residue, modification in zip(sequence, decoration)
        ],
        dtype=np.float64,
    )
    return np.concatenate(([0.0], np.cumsum(values)))


def nearest_peak_intensities(
    experimental_mz: np.ndarray,
    experimental_intensity: np.ndarray,
    theoretical_mz: np.ndarray,
    tolerance_da: float,
) -> np.ndarray:
    flat = theoretical_mz.reshape(-1)
    output = np.zeros(flat.shape, dtype=np.float32)
    finite = np.isfinite(flat)
    if not finite.any() or not experimental_mz.size:
        return output.reshape(theoretical_mz.shape)
    targets = flat[finite]
    right = np.searchsorted(experimental_mz, targets, side="left")
    left = np.clip(right - 1, 0, len(experimental_mz) - 1)
    right = np.clip(right, 0, len(experimental_mz) - 1)
    left_error = np.abs(experimental_mz[left] - targets)
    right_error = np.abs(experimental_mz[right] - targets)
    choose_right = right_error < left_error
    indexes = np.where(choose_right, right, left)
    errors = np.where(choose_right, right_error, left_error)
    matched = errors <= tolerance_da
    selected = np.zeros(targets.shape, dtype=np.float32)
    selected[matched] = experimental_intensity[indexes[matched]]
    output[np.flatnonzero(finite)] = selected
    return output.reshape(theoretical_mz.shape)


def deepflr_theoretical(sequence: str, decoration: np.ndarray) -> np.ndarray:
    length = len(sequence)
    prefix = residue_prefix_masses(sequence, decoration)
    phospho_prefix = np.concatenate(
        ([0], np.cumsum((decoration == 1).astype(np.int16)))
    )
    targets = np.full((length - 1, len(ION_SCHEMA)), np.nan, dtype=np.float64)
    for row in range(length - 1):
        for column, channel in enumerate(ION_SCHEMA):
            series = channel[0]
            charge = int(channel[-1])
            loss_code = channel[1:-1]
            phospho_losses = 2 if "2p" in loss_code else int("p" in loss_code)
            if series == "b":
                cleavage = row + 1
                neutral_mass = prefix[cleavage]
                fragment_phospho = int(phospho_prefix[cleavage])
            else:
                cleavage = row + 1
                neutral_mass = prefix[-1] - prefix[cleavage] + WATER_MASS
                fragment_phospho = int(phospho_prefix[-1] - phospho_prefix[cleavage])
            if fragment_phospho < phospho_losses:
                continue
            targets[row, column] = (
                neutral_mass + charge * PROTON_MASS - LOSS_MASSES[loss_code]
            ) / charge
    return targets


def prosit_theoretical(
    sequence: str, decoration: np.ndarray, precursor_charge: int
) -> tuple[np.ndarray, np.ndarray]:
    length = len(sequence)
    if length > PROSIT_LENGTH:
        raise ValueError(f"Prosit peptide length exceeds {PROSIT_LENGTH}")
    prefix = residue_prefix_masses(sequence, decoration)
    targets = np.full(PROSIT_CHANNELS, np.nan, dtype=np.float64)
    valid = np.zeros(PROSIT_CHANNELS, dtype=bool)
    for number in range(1, length):
        y_neutral = prefix[-1] - prefix[length - number] + WATER_MASS
        b_neutral = prefix[number]
        for charge in range(1, 4):
            if charge > precursor_charge:
                continue
            base = (number - 1) * 6
            targets[base + charge - 1] = (y_neutral + charge * PROTON_MASS) / charge
            targets[base + 3 + charge - 1] = (b_neutral + charge * PROTON_MASS) / charge
            valid[base + charge - 1] = True
            valid[base + 3 + charge - 1] = True
    return targets, valid


def normalize_deepflr(values: np.ndarray) -> np.ndarray:
    maximum = float(values.max()) if values.size else 0.0
    if maximum <= 0:
        return values.astype(np.float32)
    return np.log2(1.0 + values / maximum).astype(np.float32)


def normalize_prosit(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    output = np.full(PROSIT_CHANNELS, -1.0, dtype=np.float32)
    output[valid] = values[valid]
    maximum = float(output[valid].max()) if valid.any() else 0.0
    if maximum > 0:
        output[valid] /= maximum
    return output


def build_run(
    run_id: str,
    psm_path: Path,
    candidate_path: Path,
    mgf_path: Path,
    output_dir: Path,
    tolerance_da: float,
) -> dict:
    psms = {row["benchmark_psm_id"]: row for row in read_tsv(psm_path)}
    candidates = read_tsv(candidate_path)
    requested_scans = {int(row["native_scan"]) for row in psms.values()}
    spectra = parse_mgf(mgf_path, requested_scans)
    missing = requested_scans - set(spectra)
    if missing:
        raise ValueError(f"run {run_id} missing {len(missing)} requested MGF scans")

    candidate_ids = []
    deepflr_values = []
    deepflr_offsets = [0]
    prosit_values = []
    qc_rows = []
    for candidate in candidates:
        psm = psms[candidate["benchmark_psm_id"]]
        sequence = psm["peptide_sequence"]
        charge = int(psm["charge"])
        scan = int(psm["native_scan"])
        mz, intensity = spectra[scan]
        status = "success"
        reason = ""
        try:
            decoration = candidate_decoration(
                sequence,
                parse_sites(candidate["candidate_sites"]),
                oxidation_sites(psm["other_modifications"]),
            )
            deep_targets = deepflr_theoretical(sequence, decoration)
            deep_matched = nearest_peak_intensities(
                mz, intensity, deep_targets, tolerance_da
            )
            deep_observed = normalize_deepflr(deep_matched)
            prosit_targets, prosit_valid = prosit_theoretical(
                sequence, decoration, charge
            )
            prosit_matched = nearest_peak_intensities(
                mz, intensity, prosit_targets, tolerance_da
            )
            prosit_observed = normalize_prosit(prosit_matched, prosit_valid)
        except ValueError as error:
            status = "failed"
            reason = str(error)
            deep_targets = np.full((max(0, len(sequence) - 1), 36), np.nan)
            deep_observed = np.zeros((max(0, len(sequence) - 1), 36), dtype=np.float32)
            prosit_valid = np.zeros(PROSIT_CHANNELS, dtype=bool)
            prosit_observed = np.full(PROSIT_CHANNELS, -1.0, dtype=np.float32)
        candidate_ids.append(candidate["candidate_id"])
        deepflr_values.append(deep_observed)
        deepflr_offsets.append(deepflr_offsets[-1] + deep_observed.shape[0])
        prosit_values.append(prosit_observed)
        qc_rows.append(
            {
                "run_id": run_id,
                "candidate_id": candidate["candidate_id"],
                "spectrum_id": candidate["spectrum_id"],
                "peptide_length": len(sequence),
                "precursor_charge": charge,
                "peak_count": len(mz),
                "deepflr_valid_channels": int(np.isfinite(deep_targets).sum()),
                "deepflr_matched_channels": int(np.count_nonzero(deep_observed)),
                "prosit_valid_channels": int(prosit_valid.sum()),
                "prosit_matched_channels": int(
                    np.count_nonzero(prosit_observed[prosit_observed >= 0])
                ),
                "status": status,
                "reason_code": reason,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if deepflr_values:
        packed_deepflr = np.concatenate(deepflr_values, axis=0).astype(np.float32)
        packed_prosit = np.asarray(prosit_values, dtype=np.float32)
    else:
        # Empty candidate manifests (or fully filtered runs) must still write a
        # well-typed archive so package builds can continue past this run.
        packed_deepflr = np.zeros((0, 36), dtype=np.float32)
        packed_prosit = np.zeros((0, PROSIT_CHANNELS), dtype=np.float32)
    np.savez_compressed(
        output_dir / "candidate_ions.npz",
        # Store identifiers as a native Unicode array.  Object arrays are
        # pickled by NumPy and NumPy 2.x pickles cannot be read by the NumPy
        # 1.18 environment required by the frozen DeepFLR installation.
        candidate_id=np.asarray(candidate_ids, dtype=str),
        deepflr_values=packed_deepflr,
        deepflr_offsets=np.asarray(deepflr_offsets, dtype=np.int64),
        prosit_values=packed_prosit,
    )
    with (output_dir / "candidate_ion_qc.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QC_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(qc_rows)
    success = sum(row["status"] == "success" for row in qc_rows)
    summary = {
        "run_id": run_id,
        "psms": len(psms),
        "candidates": len(candidates),
        "success": success,
        "failed": len(candidates) - success,
        "fragment_tolerance_da": tolerance_da,
        "experimental_source": str(mgf_path.resolve()),
        "search_localization_annotations_used": False,
        "truth_used": False,
        "deepflr_storage": "packed rows x 36 with candidate offsets",
        "prosit_storage": "candidate x 174",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--run-id")
    parser.add_argument("--fragment-tolerance-da", type=float, default=0.02)
    args = parser.parse_args()
    package = args.package.resolve()
    assets = read_tsv(package / "common/run_assets.tsv")
    if args.run_id:
        assets = [row for row in assets if row["run_id"] == args.run_id]
        if not assets:
            raise ValueError(f"unknown run ID: {args.run_id}")
    summaries = []
    for asset in assets:
        run_id = asset["run_id"]
        run_common = package / "common/runs" / run_id
        output = package / "native/candidate_ions" / run_id
        expected = line_count(run_common / "candidate_manifest.tsv")
        summary_path = output / "summary.json"
        if summary_path.is_file() and (output / "candidate_ions.npz").is_file():
            prior = json.loads(summary_path.read_text())
            if prior.get("candidates") == expected and prior.get("failed") == 0:
                summaries.append(prior)
                continue
        summary = build_run(
            run_id,
            run_common / "psm_manifest.tsv",
            run_common / "candidate_manifest.tsv",
            Path(asset["mgf_path"]),
            output,
            args.fragment_tolerance_da,
        )
        summaries.append(summary)
        print(json.dumps(summary, sort_keys=True), flush=True)
    total = {
        "runs": len(summaries),
        "psms": sum(row["psms"] for row in summaries),
        "candidates": sum(row["candidates"] for row in summaries),
        "success": sum(row["success"] for row in summaries),
        "failed": sum(row["failed"] for row in summaries),
    }
    output_root = package / "native/candidate_ions"
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(
        json.dumps(total, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(total, indent=2, sort_keys=True))
    if total["failed"]:
        raise SystemExit(1)


def line_count(path: Path) -> int:
    with path.open() as handle:
        return max(0, sum(1 for _ in handle) - 1)


if __name__ == "__main__":
    main()
