"""Streaming retrieval and deterministic preprocessing of authoritative MGF spectra."""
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

import re
from pathlib import Path

import numpy as np

from phosloc.models import Spectrum


CHARGE_RE = re.compile(r"(-?\d+)")


def _preprocess(mz_values: list[float], intensities: list[float]) -> tuple[np.ndarray, np.ndarray, int]:
    mz = np.asarray(mz_values, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    invalid = int((~valid).sum())
    mz, intensity = mz[valid], intensity[valid]
    if not mz.size:
        return mz, intensity, invalid
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], intensity[order]
    # Exact duplicate coordinates are a single observable peak; retain summed intensity.
    unique, inverse = np.unique(mz, return_inverse=True)
    if len(unique) != len(mz):
        merged = np.zeros(len(unique), dtype=np.float64)
        np.add.at(merged, inverse, intensity)
        mz, intensity = unique, merged
    return mz, intensity, invalid


def load_requested_mgf(path: Path, scans: set[int]) -> dict[int, Spectrum]:
    spectra: dict[int, Spectrum] = {}
    in_block = False
    scan = None
    charge = None
    precursor_mz = None
    mz_values: list[float] = []
    intensities: list[float] = []
    with path.open(encoding="utf-8", errors="strict") as handle:
        for raw in handle:
            line = raw.strip()
            if line == "BEGIN IONS":
                if in_block:
                    raise ValueError(f"nested MGF block in {path}")
                in_block, scan, charge, precursor_mz = True, None, None, None
                mz_values, intensities = [], []
            elif not in_block:
                continue
            elif line.startswith("SCANS="):
                scan = int(line.split("=", 1)[1])
            elif line.startswith("CHARGE="):
                match = CHARGE_RE.search(line.split("=", 1)[1])
                charge = int(match.group(1)) if match else None
            elif line.startswith("PEPMASS="):
                precursor_mz = float(line.split("=", 1)[1].split()[0])
            elif line == "END IONS":
                if scan in scans:
                    if scan in spectra:
                        raise ValueError(f"duplicate scan {scan} in {path}")
                    mz, intensity, invalid = _preprocess(mz_values, intensities)
                    spectra[scan] = Spectrum(mz, intensity, precursor_mz, charge, str(path), scan, invalid)
                in_block = False
            elif line and (line[0].isdigit() or line[0] in "+-."):
                fields = line.split()
                if len(fields) >= 2:
                    try:
                        mz_values.append(float(fields[0]))
                        intensities.append(float(fields[1]))
                    except ValueError:
                        mz_values.append(float("nan"))
                        intensities.append(float("nan"))
    return spectra
