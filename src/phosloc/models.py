"""Shared immutable records for Stage 4 spectral evidence extraction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RunConfig:
    root: Path
    output: Path
    mode: str
    tolerance_da: float
    pilot_per_stratum: int
    tie_epsilon: float
    expected_counts: dict[str, int]


@dataclass(frozen=True)
class Spectrum:
    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float | None
    charge: int | None
    source_path: str
    scan: int
    invalid_peak_count: int = 0


@dataclass(frozen=True)
class Ion:
    pair_id: str
    isomer_id: str
    phosphate_positions: str
    cleavage: int
    series: str
    charge: int
    number: int
    theoretical_mz: float


@dataclass(frozen=True)
class PeakMatch:
    ion_index: int
    peak_index: int
    error_da: float
    ambiguity: str
