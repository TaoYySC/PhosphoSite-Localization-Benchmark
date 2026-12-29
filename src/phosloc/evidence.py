"""PSM-level SDI, fragmentation, and truth-independent isomer evidence."""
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

import json
import math
from collections import defaultdict

import numpy as np

from phosloc.matching import match_ions


def parse_positions(value: object) -> tuple[int, ...]:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "na"}:
        return ()
    return tuple(sorted({int(float(item)) for item in text.replace(",", ";").split(";") if item}))


def parse_other_modifications(value: object) -> tuple[tuple[int, float, str], ...]:
    records = json.loads(str(value)) if str(value).strip() not in {"", "nan", "[]"} else []
    return tuple((int(item["position"]), float(item["delta_mass"]), str(item["name"])) for item in records)


def _safe_fraction(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else math.nan


def _base(row, status: str, reason: str) -> dict:
    return {
        "dataset": row.dataset, "psm_id": row.psm_id, "spectrum_id": row.spectrum_id,
        "raw_file": row.raw_file, "scan_number": int(row.scan_number),
        "precursor_charge": int(row.precursor_charge), "fragmentation_mode": row.fragmentation_mode,
        "theoretical_peptide_key": row.theoretical_peptide_key,
        "theoretical_sdi_opportunity": row.theoretical_sdi_opportunity,
        "feature_status": status, "unsupported_reason": reason,
    }


def unsupported_result(row, reason: str) -> tuple[dict, list[dict], list[dict]]:
    fields = {
        "eligible_peak_count": math.nan, "eligible_peak_total_intensity": math.nan,
        "observed_sdi_ion_count": math.nan, "observed_sdi_cleavage_count": math.nan,
        "observed_sdi_distinct_mz_count": math.nan, "observed_sdi_coverage": math.nan,
        "min_pairwise_observed_sdi_coverage": math.nan, "mean_pairwise_observed_sdi_coverage": math.nan,
        "max_pairwise_observed_sdi_coverage": math.nan, "observed_sdi_total_intensity": math.nan,
        "observed_sdi_max_intensity": math.nan, "observed_sdi_intensity_fraction": math.nan,
        "observed_backbone_cleavage_count": math.nan, "fragmentation_coverage": math.nan,
        "matched_fragment_ion_count": math.nan, "matched_fragment_intensity_fraction": math.nan,
        "best_isomer_evidence": math.nan, "second_best_isomer_evidence": math.nan,
        "isomer_evidence_margin": math.nan, "best_isomer_id": "", "second_best_isomer_id": "",
        "best_isomer_supporting_sdi_count": math.nan, "second_best_isomer_supporting_sdi_count": math.nan,
        "isomer_evidence_status": "unavailable",
    }
    return {**_base(row, "unsupported", reason), **fields}, [], []


def process_psm(row, spectrum, reference, theoretical_core, tolerance_da: float, tie_epsilon: float):
    key = row.theoretical_peptide_key
    isomers = reference.isomers(key)
    pairs = reference.pairs(key)
    ions = reference.ions(key)
    if not isomers:
        return unsupported_result(row, "missing_stage3_isomers")
    pair_ions: dict[str, list] = defaultdict(list)
    for ion in ions:
        pair_ions[ion.pair_id].append(ion)

    match_rows: list[dict] = []
    pair_coverage: dict[tuple[str, str], float] = {}
    observed_identity_by_isomer: dict[str, set[tuple]] = defaultdict(set)
    observed_peaks_by_isomer: dict[str, set[int]] = defaultdict(set)
    theoretical_identity_by_isomer: dict[str, set[tuple]] = defaultdict(set)

    for pair_id, (isomer_a, isomer_b) in pairs.items():
        current = pair_ions.get(pair_id, [])
        theoretical_mz = np.asarray([ion.theoretical_mz for ion in current], dtype=float)
        assignments = match_ions(theoretical_mz, spectrum.mz, tolerance_da)
        unique_assignments = []
        for assignment in assignments:
            ion = current[assignment.ion_index]
            observed = float(spectrum.mz[assignment.peak_index])
            compatible_isomers = {
                candidate.isomer_id for candidate in current
                if abs(candidate.theoretical_mz - observed) <= tolerance_da
            }
            ambiguity = assignment.ambiguity
            if len(compatible_isomers) > 1:
                ambiguity = "cross_isomer_ambiguous"
            if ambiguity == "unique":
                unique_assignments.append(assignment)
                identity = (ion.cleavage, ion.series)
                observed_identity_by_isomer[ion.isomer_id].add((pair_id, *identity))
                observed_peaks_by_isomer[ion.isomer_id].add(assignment.peak_index)
            match_rows.append({
                "dataset": row.dataset, "psm_id": row.psm_id, "spectrum_id": row.spectrum_id,
                "theoretical_peptide_key": key, "isomer_pair_id": pair_id,
                "candidate_isomer_id": ion.isomer_id, "phosphate_positions": ion.phosphate_positions,
                "cleavage_position": ion.cleavage, "ion_series": ion.series,
                "ion_charge": ion.charge, "ion_number": ion.number,
                "theoretical_mz": ion.theoretical_mz, "observed_mz": observed,
                "mass_error_da": observed - ion.theoretical_mz,
                "mass_error_ppm": (observed - ion.theoretical_mz) / ion.theoretical_mz * 1e6,
                "matched_intensity": float(spectrum.intensity[assignment.peak_index]),
                "experimental_peak_index": assignment.peak_index,
                "ambiguity_status": ambiguity,
            })
        for isomer_id in (isomer_a, isomer_b):
            theory = {(ion.cleavage, ion.series) for ion in current if ion.isomer_id == isomer_id}
            observed = {
                (current[a.ion_index].cleavage, current[a.ion_index].series)
                for a in unique_assignments if current[a.ion_index].isomer_id == isomer_id
            }
            theoretical_identity_by_isomer[isomer_id].update((pair_id, *identity) for identity in theory)
            coverage = _safe_fraction(len(observed), len(theory))
            pair_coverage[(pair_id, isomer_id)] = coverage

    # Candidate scoring and ranking end here. No ground-truth field has been read.
    score_rows = []
    for isomer_id, positions in isomers.items():
        coverages = [value for (pair_id, candidate), value in pair_coverage.items()
                     if candidate == isomer_id and math.isfinite(value)]
        score = float(np.mean(coverages)) if coverages else math.nan
        supporting = len(observed_identity_by_isomer[isomer_id])
        opportunities = len(theoretical_identity_by_isomer[isomer_id])
        score_rows.append({
            "dataset": row.dataset, "psm_id": row.psm_id, "spectrum_id": row.spectrum_id,
            "theoretical_peptide_key": key, "positional_isomer_id": isomer_id,
            "phosphate_positions": positions, "isomer_evidence_score": score,
            "supporting_sdi_count": supporting, "theoretical_sdi_opportunity_count": opportunities,
            "pairwise_comparisons_scored": len(coverages),
            "scoring_rule": "mean_pairwise_identity_coverage",
        })
    finite_scores = [item for item in score_rows if math.isfinite(item["isomer_evidence_score"])]
    finite_scores.sort(key=lambda item: (-item["isomer_evidence_score"], item["positional_isomer_id"]))
    if len(isomers) == 1:
        best, second, evidence_status = score_rows[0], None, "no_localization_discrimination_required"
    elif len(finite_scores) < 2:
        best = finite_scores[0] if finite_scores else None
        second, evidence_status = None, "insufficient_theoretical_opportunity"
    else:
        best, second = finite_scores[:2]
        evidence_status = "tied" if abs(best["isomer_evidence_score"] - second["isomer_evidence_score"]) <= tie_epsilon else "resolved"

    # Synthetic truth is accessed only after truth-independent ranking is final.
    true_positions = ";".join(map(str, parse_positions(row.true_phosphorylation_sites)))
    true_ids = [isomer_id for isomer_id, positions in isomers.items() if positions == true_positions]
    true_id = true_ids[0] if len(true_ids) == 1 else None
    true_pair_coverages = [
        value for (_, candidate), value in pair_coverage.items()
        if candidate == true_id and math.isfinite(value)
    ] if true_id is not None else []
    true_theory = theoretical_identity_by_isomer[true_id] if true_id is not None else set()
    true_observed = observed_identity_by_isomer[true_id] if true_id is not None else set()
    true_peaks = observed_peaks_by_isomer[true_id] if true_id is not None else set()
    true_intensities = spectrum.intensity[list(true_peaks)] if true_peaks else np.asarray([], dtype=float)

    backbone_identities: set[tuple[int, str]] = set()
    backbone_peaks: set[int] = set()
    if true_id is not None:
        peptide = theoretical_core.TheoreticalPeptide(
            str(row.peptide_sequence), parse_positions(row.candidate_sites), int(row.phosphate_count),
            int(row.precursor_charge), str(row.fragmentation_mode), parse_other_modifications(row.other_modifications),
        )
        backbone = theoretical_core.fragment_ions(peptide, parse_positions(row.true_phosphorylation_sites))
        backbone_assignments = match_ions(
            np.asarray([ion["theoretical_mz"] for ion in backbone], dtype=float), spectrum.mz, tolerance_da
        )
        backbone_identities = {(backbone[item.ion_index]["cleavage_position"], backbone[item.ion_index]["ion_series"])
                               for item in backbone_assignments if item.ambiguity == "unique"}
        backbone_peaks = {item.peak_index for item in backbone_assignments if item.ambiguity == "unique"}
    eligible_total = float(spectrum.intensity.sum())
    backbone_intensity = float(spectrum.intensity[list(backbone_peaks)].sum()) if backbone_peaks else 0.0

    features = {
        **_base(row, "success" if true_id is not None else "truth_independent_only",
                "" if true_id is not None else "truth_dependent_features_unavailable"),
        "eligible_peak_count": len(spectrum.mz), "eligible_peak_total_intensity": eligible_total,
        "observed_sdi_ion_count": len(true_observed) if true_id is not None else math.nan,
        "observed_sdi_cleavage_count": len({identity[1] for identity in true_observed}) if true_id is not None else math.nan,
        "observed_sdi_distinct_mz_count": len(true_peaks) if true_id is not None else math.nan,
        "observed_sdi_coverage": _safe_fraction(len(true_observed), len(true_theory)) if true_id is not None else math.nan,
        "min_pairwise_observed_sdi_coverage": min(true_pair_coverages) if true_pair_coverages else math.nan,
        "mean_pairwise_observed_sdi_coverage": float(np.mean(true_pair_coverages)) if true_pair_coverages else math.nan,
        "max_pairwise_observed_sdi_coverage": max(true_pair_coverages) if true_pair_coverages else math.nan,
        "observed_sdi_total_intensity": (float(true_intensities.sum()) if true_intensities.size else 0.0) if true_id is not None else math.nan,
        "observed_sdi_max_intensity": (float(true_intensities.max()) if true_intensities.size else 0.0) if true_id is not None else math.nan,
        "observed_sdi_intensity_fraction": _safe_fraction(float(true_intensities.sum()), eligible_total) if true_id is not None else math.nan,
        "observed_backbone_cleavage_count": len({identity[0] for identity in backbone_identities}) if true_id is not None else math.nan,
        "fragmentation_coverage": _safe_fraction(len({identity[0] for identity in backbone_identities}), len(row.peptide_sequence) - 1) if true_id is not None else math.nan,
        "matched_fragment_ion_count": len(backbone_identities) if true_id is not None else math.nan,
        "matched_fragment_intensity_fraction": _safe_fraction(backbone_intensity, eligible_total) if true_id is not None else math.nan,
        "best_isomer_evidence": best["isomer_evidence_score"] if best else math.nan,
        "second_best_isomer_evidence": second["isomer_evidence_score"] if second else math.nan,
        "isomer_evidence_margin": (best["isomer_evidence_score"] - second["isomer_evidence_score"]) if best and second else math.nan,
        "best_isomer_id": best["positional_isomer_id"] if best else "",
        "second_best_isomer_id": second["positional_isomer_id"] if second else "",
        "best_isomer_supporting_sdi_count": best["supporting_sdi_count"] if best else math.nan,
        "second_best_isomer_supporting_sdi_count": second["supporting_sdi_count"] if second else math.nan,
        "isomer_evidence_status": evidence_status,
    }
    return features, match_rows, score_rows
