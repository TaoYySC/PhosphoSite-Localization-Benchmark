"""Conservative one-to-one assignment of theoretical coordinates to peaks."""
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

import numpy as np

from phosloc.models import PeakMatch


def match_ions(theoretical_mz: np.ndarray, experimental_mz: np.ndarray, tolerance_da: float) -> list[PeakMatch]:
    """Assign each peak and ion at most once, minimizing absolute mass error.

    Candidate edges are sorted by error, then theoretical and peak indexes for
    deterministic greedy assignment. Ions tied at exactly the same error for a
    peak are marked ambiguous and excluded from unique evidence.
    """
    if not len(theoretical_mz) or not len(experimental_mz):
        return []
    edges: list[tuple[float, int, int]] = []
    for ion_index, target in enumerate(theoretical_mz):
        left = int(np.searchsorted(experimental_mz, target - tolerance_da, side="left"))
        right = int(np.searchsorted(experimental_mz, target + tolerance_da, side="right"))
        for peak_index in range(left, right):
            edges.append((abs(float(experimental_mz[peak_index] - target)), ion_index, peak_index))
    edges.sort(key=lambda item: (item[0], item[1], item[2]))
    tie_counts: dict[tuple[int, float], int] = {}
    for error, _, peak_index in edges:
        key = (peak_index, round(error, 12))
        tie_counts[key] = tie_counts.get(key, 0) + 1
    used_ions: set[int] = set()
    used_peaks: set[int] = set()
    output: list[PeakMatch] = []
    for error, ion_index, peak_index in edges:
        if ion_index in used_ions or peak_index in used_peaks:
            continue
        ambiguity = "ambiguous_equal_error" if tie_counts[(peak_index, round(error, 12))] > 1 else "unique"
        used_ions.add(ion_index)
        used_peaks.add(peak_index)
        output.append(PeakMatch(ion_index, peak_index, error, ambiguity))
    return output


def exclude_cross_isomer_peak_ambiguity(matches: list[PeakMatch], isomer_ids: list[str]) -> list[PeakMatch]:
    by_peak: dict[int, set[str]] = {}
    for match in matches:
        by_peak.setdefault(match.peak_index, set()).add(isomer_ids[match.ion_index])
    return [
        PeakMatch(match.ion_index, match.peak_index, match.error_da,
                  "cross_isomer_ambiguous" if len(by_peak[match.peak_index]) > 1 else match.ambiguity)
        for match in matches
    ]
