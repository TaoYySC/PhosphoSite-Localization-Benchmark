#!/usr/bin/env python3
"""Build Figure 2 geometry tables from primary theoretical and spectral evidence.

Baseline comparisons use intact b/y ions, charges 1+ and 2+, no neutral losses,
and a 0.02 Da match tolerance. The selected pair is the reference-alternative
pair with the fewest theoretical reference-side SDIs, then the lowest
alternative residue coordinate.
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
from phosloc.paths import DATA

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/phosloc"))
import phosloc.theoretical_core as core  # noqa: E402

ROOT = DATA
KEY = ["dataset", "psm_id"]
STAGE3 = ROOT / "results/shared_failure_analysis/03_theoretical_features"
SPECTRAL = ROOT / "results/shared_failure_analysis/04_spectral_evidence/full"
PAIRWISE = ROOT / "results/pairwise_diagnostic_information_v1"
OUT = ROOT / "results/unified_strict_accuracy/figure2/plot_data"
PRIMARY = [
    ROOT / "results/unified_strict_accuracy/figure1/plot_data/input_psms.parquet",
    ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm/plot_data/input_psms.parquet",
]
TOLERANCE = 0.02


def load_primary() -> pd.DataFrame:
    for path in PRIMARY:
        if path.is_file():
            frame = pd.read_parquet(path)
            frame = frame.loc[frame.dataset.isin(["PXD000138", "PXD031171"])].copy()
            if not frame.empty:
                return frame.drop_duplicates(KEY)
    raise FileNotFoundError("primary PSM annotations were not found")


def retained_identities(ions: list[dict]) -> set[tuple]:
    if not ions:
        return set()
    mz = np.asarray([ion["theoretical_mz"] for ion in ions], dtype=float)
    keep = core._unique_within(mz, TOLERANCE)
    identities = set()
    for ion, selected in zip(ions, keep):
        if selected:
            identities.add((
                ion["cleavage_position"], ion["ion_series"],
                ion["phosphorylation_count_in_fragment"], ion["modification_composition"],
            ))
    return identities


def peptide_from_row(row) -> core.TheoreticalPeptide:
    other = tuple()
    if isinstance(row.other_modifications, str) and row.other_modifications not in ("", "[]"):
        parsed = json.loads(row.other_modifications)
        other = tuple((int(item["position"]), float(item["delta_mass"]), str(item["name"])) for item in parsed)
    sites = core.parse_positions(row.candidate_sites)
    return core.TheoreticalPeptide(
        str(row.peptide_sequence), sites, int(row.phosphate_count),
        int(row.precursor_charge), str(row.fragmentation_mode), other,
    )


def pair_metrics(peptide: core.TheoreticalPeptide, truth: int, alternative: int) -> dict:
    ions_true = core.fragment_ions(peptide, (truth,))
    ions_alt = core.fragment_ions(peptide, (alternative,))
    identities_true = retained_identities(ions_true)
    identities_alt = retained_identities(ions_alt)
    union = identities_true | identities_alt
    shared = identities_true & identities_alt
    summary, sdi_rows = core.compare_isomers(
        peptide, "truth", (truth,), "alternative", (alternative,), TOLERANCE,
    )
    true_sdi = {
        (row["cleavage_position"], row["ion_series"])
        for row in sdi_rows if row["positional_isomer_id"] == "truth"
    }
    diagnostic_cleavages = {identity[0] for identity in identities_true ^ identities_alt}
    bonds = max(len(peptide.sequence) - 1, 1)
    return {
        "jaccard_similarity": (len(shared) / len(union)) if union else np.nan,
        "diagnostic_cleavage_count": len(diagnostic_cleavages),
        "cleavage_density": len(diagnostic_cleavages) / bonds,
        "theoretical_sdi_count": len(true_sdi),
        "true_sdi_keys": true_sdi,
        "pair_summary": summary,
    }


def observed_pair_coverage(matches: pd.DataFrame, psm_id: str, pair_id: str, truth: int, alternative: int, theoretical: int) -> tuple[int, int, float]:
    local = matches.loc[
        matches.psm_id.eq(psm_id) & matches.isomer_pair_id.eq(pair_id) & matches.ambiguity_status.eq("unique")
    ]
    truth_hits = local.loc[local.phosphate_positions.astype(str).eq(str(truth))]
    alt_hits = local.loc[local.phosphate_positions.astype(str).eq(str(alternative))]
    truth_count = int(truth_hits.drop_duplicates(["cleavage_position", "ion_series"]).shape[0])
    alt_count = int(alt_hits.drop_duplicates(["cleavage_position", "ion_series"]).shape[0])
    coverage = truth_count / theoretical if theoretical > 0 else np.nan
    return truth_count, alt_count, coverage


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PAIRWISE.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(STAGE3 / "theoretical_psm_features.tsv", sep="\t", low_memory=False)
    features = features.loc[features.feature_status.ne("unsupported")].copy()
    primary = load_primary()
    keep = [column for column in [
        "truth_sites", "raw_file", "native_scan", "run_id", "candidate_count",
        "charge", "n_phospho", "truth_validity",
    ] if column in primary.columns]
    features = features.merge(primary[KEY + keep], on=KEY, how="inner", validate="one_to_one")
    matches = pd.read_csv(
        SPECTRAL / "experimental_sdi_matches.tsv.gz", sep="\t",
        usecols=["dataset", "psm_id", "isomer_pair_id", "phosphate_positions",
                 "cleavage_position", "ion_series", "ambiguity_status"],
    )
    pairs = pd.read_csv(STAGE3 / "theoretical_sdi_pairs.tsv.gz", sep="\t")
    geometry_rows, metric_rows, selected_rows, truth_rows = [], [], [], []

    for row in features.itertuples(index=False):
        truth_sites = core.parse_positions(row.truth_sites)
        if len(truth_sites) != 1:
            continue
        truth = int(truth_sites[0])
        peptide = peptide_from_row(row)
        alternatives = [site for site in peptide.candidate_sites if site != truth]
        local_pairs = pairs.loc[pairs.theoretical_peptide_key.eq(row.theoretical_peptide_key)]
        pair_records = []
        for alternative in alternatives:
            metrics = pair_metrics(peptide, truth, alternative)
            match = local_pairs.loc[
                ((local_pairs.positions_a.astype(int).eq(truth) & local_pairs.positions_b.astype(int).eq(alternative))
                 | (local_pairs.positions_a.astype(int).eq(alternative) & local_pairs.positions_b.astype(int).eq(truth)))
            ]
            if match.empty:
                continue
            pair_id = str(match.isomer_pair_id.iloc[0])
            observed, alternative_observed, coverage = observed_pair_coverage(
                matches, row.psm_id, pair_id, truth, alternative, metrics["theoretical_sdi_count"]
            )
            record = {
                "dataset": row.dataset, "psm_id": row.psm_id, "pair_id": pair_id,
                "true_sites": str(truth), "alternative_sites": str(alternative),
                "theoretical_sdi_count": metrics["theoretical_sdi_count"],
                "observed_sdi_count": observed, "sdi_coverage": coverage,
                "jaccard_similarity": metrics["jaccard_similarity"],
                "diagnostic_cleavage_count": metrics["diagnostic_cleavage_count"],
                "cleavage_density": metrics["cleavage_density"],
                "alternative_position": alternative,
            }
            pair_records.append(record)
            truth_rows.append({
                "dataset": row.dataset, "psm_id": row.psm_id, "isomer_pair_id": pair_id,
                "truth": str(truth), "alternative": str(alternative),
                "T": metrics["theoretical_sdi_count"], "O_truth": observed,
                "O_alternative": alternative_observed, "coverage": coverage, "truth_pair_class": "",
            })
        if not pair_records:
            continue
        pair_frame = pd.DataFrame(pair_records)
        selected = pair_frame.sort_values(["theoretical_sdi_count", "alternative_position"]).iloc[0]
        geometry_rows.append({
            "dataset": row.dataset, "psm_id": row.psm_id,
            "mean_pair_jaccard": float(pair_frame.jaccard_similarity.mean()),
            "mean_cleavage_density": float(pair_frame.cleavage_density.mean()),
            "minimum_pairwise_sdi_count": int(pair_frame.theoretical_sdi_count.min()),
            "mean_pair_sdi": float(pair_frame.theoretical_sdi_count.mean()),
            "mean_diagnostic_cleavages": float(pair_frame.diagnostic_cleavage_count.mean()),
        })
        metric_rows.append({
            "dataset": row.dataset, "psm_id": row.psm_id, "spectrum_id": row.spectrum_id,
            "raw_file": row.raw_file, "run_id": getattr(row, "run_id", ""),
            "native_scan": getattr(row, "native_scan", np.nan),
            "peptide_sequence": row.peptide_sequence, "charge": getattr(row, "charge", row.precursor_charge),
            "n_phospho": getattr(row, "n_phospho", 1), "candidate_sites": row.candidate_sites,
            "candidate_count": getattr(row, "candidate_count", len(peptide.candidate_sites)),
            "truth_sites": str(truth), "truth_validity": getattr(row, "truth_validity", ""),
            "other_modifications": row.other_modifications,
            "minimum_pairwise_sdi_count": int(pair_frame.theoretical_sdi_count.min()),
            "mean_pairwise_sdi_count": float(pair_frame.theoretical_sdi_count.mean()),
            "mean_pairwise_sdi_coverage": float(pair_frame.sdi_coverage.mean()),
            "nearest_candidate_distance": float(min(abs(alternative - truth) for alternative in alternatives)),
            "length": len(str(row.peptide_sequence)),
        })
        selected_rows.append({
            **selected.to_dict(),
            "candidate_count": getattr(row, "candidate_count", len(peptide.candidate_sites)),
            "peptide_sequence": row.peptide_sequence, "candidate_sites": row.candidate_sites,
            "truth_sites": str(truth), "true_position": str(truth),
            "charge": getattr(row, "charge", row.precursor_charge),
            "other_modifications": row.other_modifications,
            "raw_file": row.raw_file, "native_scan": getattr(row, "native_scan", np.nan),
            "run_id": getattr(row, "run_id", ""), "n_phospho": getattr(row, "n_phospho", 1),
            "truth_validity": getattr(row, "truth_validity", ""),
            "minimum_pairwise_sdi_count": int(pair_frame.theoretical_sdi_count.min()),
            "selection_rule": "fewest theoretical SDIs, then lowest alternative coordinate",
        })

    geometry = pd.DataFrame(geometry_rows)
    metrics = pd.DataFrame(metric_rows)
    selected = pd.DataFrame(selected_rows)
    if geometry.empty:
        raise RuntimeError("primary geometry tables are empty")
    geometry.to_parquet(OUT / "psm_geometry.parquet", index=False)
    metrics.to_parquet(OUT / "psm_sdi_metrics.parquet", index=False)
    selected.to_parquet(OUT / "selected_minimum_count_pairs.parquet", index=False)
    pd.DataFrame(truth_rows).to_csv(PAIRWISE / "truth_pairwise_T_O.tsv.gz", sep="\t", index=False)
    print("wrote primary geometry", OUT, flush=True)


if __name__ == "__main__":
    main()
