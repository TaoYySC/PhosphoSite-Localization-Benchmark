"""Truth-independent theoretical phosphoisomer and fragment calculations.

Mass constants and ion compositions come from the vendored Pyteomics 4.7.5
used by the project's audited SDI workflow. Residue positions are one-based.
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

import hashlib
import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


ROOT = DATA
VENDOR = ROOT / "results/PXD031171/formal/sdi/vendor"
sys.path.insert(0, str(VENDOR))
from pyteomics import mass  # noqa: E402


PHOSPHO_MASS = 79.966331
OXIDATION_MASS = 15.99491461957
PROTON_MASS = mass.nist_mass["H+"][0][0]
WATER_MASS = mass.calculate_mass(formula="H2O")
THEORETICAL_SEPARATION_DA = 0.02
MODEL_VERSION = "intact-backbone-v1"

ION_MODEL = {
    "HCD": (("b", "b", "prefix"), ("y", "y", "suffix")),
    "CID": (("b", "b", "prefix"), ("y", "y", "suffix")),
    "ETD": (("c", "c", "prefix"), ("z", "z-dot", "suffix")),
}


def _neutral_offset(pyteomics_ion_type: str) -> float:
    composition = mass.Composition(formula="H2O") + mass.std_ion_comp[pyteomics_ion_type]
    return mass.calculate_mass(composition=composition)


ION_NEUTRAL_OFFSET = {
    label: _neutral_offset(pyteomics_type)
    for definitions in ION_MODEL.values()
    for label, pyteomics_type, _ in definitions
}


@dataclass(frozen=True)
class TheoreticalPeptide:
    sequence: str
    candidate_sites: tuple[int, ...]
    phosphate_count: int
    precursor_charge: int
    fragmentation_mode: str
    other_modifications: tuple[tuple[int, float, str], ...] = ()

    def validate(self) -> None:
        if len(self.sequence) < 2 or any(aa not in mass.std_aa_mass for aa in self.sequence):
            raise ValueError("invalid_sequence")
        if self.fragmentation_mode not in ION_MODEL:
            raise ValueError("unsupported_fragmentation_mode")
        if self.precursor_charge < 1:
            raise ValueError("invalid_precursor_charge")
        if self.phosphate_count < 1 or self.phosphate_count > len(self.candidate_sites):
            raise ValueError("invalid_phosphate_count")
        if tuple(sorted(set(self.candidate_sites))) != self.candidate_sites:
            raise ValueError("candidate_sites_not_sorted_unique")
        for position in self.candidate_sites:
            if position < 1 or position > len(self.sequence) or self.sequence[position - 1] not in "STY":
                raise ValueError("invalid_candidate_site")
        for position, delta, _ in self.other_modifications:
            if position < 1 or position > len(self.sequence) or not math.isfinite(delta):
                raise ValueError("invalid_other_modification")
            if position in self.candidate_sites:
                raise ValueError("candidate_site_has_conflicting_other_modification")


def parse_positions(value) -> tuple[int, ...]:
    if value is None or str(value).strip() in {"", "NA", "nan"}:
        return ()
    return tuple(sorted({int(float(item)) for item in re.split(r"[;,|]", str(value)) if item.strip()}))


def parse_mass_delta_sequence(modified_sequence: str, sequence: str, expected_phosphates: int) -> tuple[tuple[int, float, str], ...]:
    """Parse the sanitized mass-delta syntax and retain all non-phospho mods."""
    text = str(modified_sequence).strip("_")
    tokens = list(re.finditer(r"([A-Z])((?:\[[+-]?\d+(?:\.\d+)?\])*)", text))
    if "".join(token.group(0) for token in tokens) != text:
        raise ValueError("ambiguous_or_unsupported_modification_syntax")
    if "".join(token.group(1) for token in tokens) != sequence:
        raise ValueError("modified_sequence_mismatch")
    phosphates = 0
    other = []
    for position, token in enumerate(tokens, 1):
        tags = re.findall(r"\[([^]]+)\]", token.group(2))
        if len(tags) > 1:
            raise ValueError("multiple_modifications_on_residue")
        for tag in tags:
            delta = float(tag)
            residue = sequence[position - 1]
            if abs(delta - PHOSPHO_MASS) < .001 and residue in "STY":
                phosphates += 1
            elif abs(delta - OXIDATION_MASS) < .001 and residue == "M":
                other.append((position, OXIDATION_MASS, "Oxidation"))
            else:
                raise ValueError(f"unsupported_modification_{tag}")
    if phosphates != int(expected_phosphates):
        raise ValueError("modified_sequence_phosphate_count_mismatch")
    return tuple(other)


def enumerate_isomers(peptide: TheoreticalPeptide, maximum_isomers: int = 100) -> list[tuple[int, ...]]:
    peptide.validate()
    count = math.comb(len(peptide.candidate_sites), peptide.phosphate_count)
    if count > maximum_isomers:
        raise ValueError(f"isomer_limit_exceeded_{count}_gt_{maximum_isomers}")
    return list(itertools.combinations(peptide.candidate_sites, peptide.phosphate_count))


def peptide_key(peptide: TheoreticalPeptide, tolerance_da: float = THEORETICAL_SEPARATION_DA) -> str:
    peptide.validate()
    payload = {
        "sequence": peptide.sequence, "candidate_sites": peptide.candidate_sites,
        "phosphate_count": peptide.phosphate_count, "precursor_charge": peptide.precursor_charge,
        "fragmentation_mode": peptide.fragmentation_mode,
        "other_modifications": peptide.other_modifications,
        "tolerance_da": tolerance_da, "model_version": MODEL_VERSION,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return digest[:24]


def fragment_ions(peptide: TheoreticalPeptide, phosphate_positions: tuple[int, ...]) -> list[dict]:
    peptide.validate()
    if len(phosphate_positions) != peptide.phosphate_count or not set(phosphate_positions) <= set(peptide.candidate_sites):
        raise ValueError("invalid_phosphate_positions")
    length = len(peptide.sequence)
    residue_masses = np.asarray([mass.std_aa_mass[aa] for aa in peptide.sequence], dtype=float)
    for position, delta, _ in peptide.other_modifications:
        residue_masses[position - 1] += delta
    for position in phosphate_positions:
        residue_masses[position - 1] += PHOSPHO_MASS
    prefix = np.r_[0.0, residue_masses.cumsum()]
    output = []
    max_charge = min(2, peptide.precursor_charge)
    for cleavage in range(1, length):
        for series, _, direction in ION_MODEL[peptide.fragmentation_mode]:
            if direction == "prefix":
                start, stop = 0, cleavage
                ion_number = cleavage
            else:
                start, stop = cleavage, length
                ion_number = length - cleavage
            neutral_mass = float(prefix[stop] - prefix[start] + ION_NEUTRAL_OFFSET[series])
            phosphates_in_fragment = sum(start < position <= stop for position in phosphate_positions)
            other = [
                {"position": position, "delta_mass": delta, "name": name}
                for position, delta, name in peptide.other_modifications if start < position <= stop
            ]
            modification_composition = json.dumps(
                {"phosphate_count": phosphates_in_fragment, "other": other},
                sort_keys=True, separators=(",", ":"),
            )
            for charge in range(1, max_charge + 1):
                output.append({
                    "cleavage_position": cleavage, "ion_series": series,
                    "ion_number": ion_number, "fragment_charge": charge,
                    "theoretical_neutral_mass": neutral_mass,
                    "theoretical_mz": (neutral_mass + charge * PROTON_MASS) / charge,
                    "phosphorylation_count_in_fragment": phosphates_in_fragment,
                    "modification_composition": modification_composition,
                })
    return output


def _unique_within(mz: np.ndarray, tolerance_da: float) -> np.ndarray:
    order = np.argsort(mz, kind="stable")
    sorted_mz = mz[order]
    ambiguous = np.zeros(len(mz), dtype=bool)
    for index in range(len(sorted_mz) - 1):
        if sorted_mz[index + 1] - sorted_mz[index] <= tolerance_da:
            ambiguous[order[index]] = True
            ambiguous[order[index + 1]] = True
    return ~ambiguous


def _absent_from_competitor(mz: np.ndarray, competitor_mz: np.ndarray, tolerance_da: float) -> np.ndarray:
    competitor = np.sort(competitor_mz)
    left = np.searchsorted(competitor, mz - tolerance_da, side="left")
    right = np.searchsorted(competitor, mz + tolerance_da, side="right")
    return right == left


def distinct_mz_count(values: list[float], tolerance_da: float) -> int:
    if not values:
        return 0
    ordered = np.sort(np.asarray(values, dtype=float))
    return int(1 + np.sum(np.diff(ordered) > tolerance_da))


def compare_isomers(
    peptide: TheoreticalPeptide,
    isomer_a_id: str,
    positions_a: tuple[int, ...],
    isomer_b_id: str,
    positions_b: tuple[int, ...],
    tolerance_da: float = THEORETICAL_SEPARATION_DA,
) -> tuple[dict, list[dict]]:
    ions_a = fragment_ions(peptide, positions_a)
    ions_b = fragment_ions(peptide, positions_b)
    mz_a = np.asarray([ion["theoretical_mz"] for ion in ions_a])
    mz_b = np.asarray([ion["theoretical_mz"] for ion in ions_b])
    discriminating_a = _unique_within(mz_a, tolerance_da) & _absent_from_competitor(mz_a, mz_b, tolerance_da)
    discriminating_b = _unique_within(mz_b, tolerance_da) & _absent_from_competitor(mz_b, mz_a, tolerance_da)
    rows = []
    for isomer_id, positions, ions, selected in [
        (isomer_a_id, positions_a, ions_a, discriminating_a),
        (isomer_b_id, positions_b, ions_b, discriminating_b),
    ]:
        for ion, keep in zip(ions, selected):
            if keep:
                rows.append({
                    "positional_isomer_id": isomer_id,
                    "phosphate_positions": ";".join(map(str, positions)),
                    **ion, "discrimination_status": "discriminating",
                })
    cleavages = {row["cleavage_position"] for row in rows}
    collapsed_identities = {
        (row["positional_isomer_id"], row["cleavage_position"], row["ion_series"])
        for row in rows
    }
    summary = {
        "discriminating_cleavage_count": len(cleavages),
        "discriminating_ion_count": len(collapsed_identities),
        "distinct_discriminating_mz_count": distinct_mz_count(
            [row["theoretical_mz"] for row in rows], tolerance_da
        ),
        "supported_ion_series": ";".join(sorted({row["ion_series"] for row in rows})),
        "isomer_a_discriminating_charge_rows": int(discriminating_a.sum()),
        "isomer_b_discriminating_charge_rows": int(discriminating_b.sum()),
    }
    return summary, rows


def aggregate_pairwise(pair_summaries: list[dict]) -> dict:
    if not pair_summaries:
        return {
            "theoretical_sdi_opportunity": np.nan,
            "min_pairwise_discriminating_cleavages": np.nan,
            "mean_pairwise_discriminating_cleavages": np.nan,
            "max_pairwise_discriminating_cleavages": np.nan,
            "min_pairwise_discriminating_ions": np.nan,
            "mean_pairwise_discriminating_ions": np.nan,
            "max_pairwise_discriminating_ions": np.nan,
            "fraction_distinguishable_isomer_pairs": np.nan,
        }
    cleavages = np.asarray([row["discriminating_cleavage_count"] for row in pair_summaries], dtype=float)
    ions = np.asarray([row["discriminating_ion_count"] for row in pair_summaries], dtype=float)
    return {
        "theoretical_sdi_opportunity": float(cleavages.min()),
        "min_pairwise_discriminating_cleavages": float(cleavages.min()),
        "mean_pairwise_discriminating_cleavages": float(cleavages.mean()),
        "max_pairwise_discriminating_cleavages": float(cleavages.max()),
        "min_pairwise_discriminating_ions": float(ions.min()),
        "mean_pairwise_discriminating_ions": float(ions.mean()),
        "max_pairwise_discriminating_ions": float(ions.max()),
        "fraction_distinguishable_isomer_pairs": float(np.mean(cleavages > 0)),
    }
