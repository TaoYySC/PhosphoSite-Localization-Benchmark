"""Stage 4 output schemas, documentation, validation summaries, and diagnostics."""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class GzipTsvWriter:
    def __init__(self, path: Path, fields: list[str]):
        self.handle = gzip.open(path, "wt", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        self.writer.writeheader()

    def writerows(self, rows) -> None:
        self.writer.writerows(rows)

    def close(self) -> None:
        self.handle.close()


MATCH_FIELDS = [
    "dataset", "psm_id", "spectrum_id", "theoretical_peptide_key", "isomer_pair_id",
    "candidate_isomer_id", "phosphate_positions", "cleavage_position", "ion_series", "ion_charge",
    "ion_number", "theoretical_mz", "observed_mz", "mass_error_da", "mass_error_ppm",
    "matched_intensity", "experimental_peak_index", "ambiguity_status",
]
SCORE_FIELDS = [
    "dataset", "psm_id", "spectrum_id", "theoretical_peptide_key", "positional_isomer_id",
    "phosphate_positions", "isomer_evidence_score", "supporting_sdi_count",
    "theoretical_sdi_opportunity_count", "pairwise_comparisons_scored", "scoring_rule",
]


def validation_rows(features: pd.DataFrame, input_count: int, tolerance_da: float) -> list[dict]:
    rows = []
    def add(dataset, check, observed, expected, passed, severity="warning"):
        rows.append({"dataset": dataset, "check": check, "observed": observed, "expected": expected,
                     "passed": bool(passed), "severity": severity})
    add("ALL", "preserved_input_psms", len(features), input_count, len(features) == input_count, "critical")
    add("ALL", "unique_psm_rows", int(~features.duplicated(["dataset", "psm_id"]).any()), 1,
        not features.duplicated(["dataset", "psm_id"]).any(), "critical")
    add("ALL", "matching_tolerance_da", tolerance_da, tolerance_da, tolerance_da > 0, "critical")
    for dataset, group in features.groupby("dataset"):
        successful = group.feature_status.eq("success")
        coverage_columns = ["observed_sdi_coverage", "min_pairwise_observed_sdi_coverage",
                            "mean_pairwise_observed_sdi_coverage", "max_pairwise_observed_sdi_coverage",
                            "observed_sdi_intensity_fraction", "fragmentation_coverage",
                            "matched_fragment_intensity_fraction"]
        bounded = group[coverage_columns].stack().between(0, 1, inclusive="both").all()
        add(dataset, "coverage_values_within_unit_interval", bool(bounded), True, bounded, "critical")
        add(dataset, "explicit_status_for_every_psm", int(group.feature_status.notna().sum()), len(group),
            group.feature_status.notna().all(), "critical")
        add(dataset, "successfully_processed_psms", int(successful.sum()), len(group), True, "informational")
        add(dataset, "unsupported_psms", int((~successful).sum()), 0, True, "informational")
        mapping_failures = group.unsupported_reason.isin(["missing_experimental_spectrum", "precursor_charge_mismatch"]).sum()
        add(dataset, "psm_to_spectrum_mapping_failures", int(mapping_failures), 0,
            mapping_failures == 0, "critical")
        noninflated = (group.loc[successful, "observed_sdi_distinct_mz_count"] <= group.loc[successful, "eligible_peak_count"]).all()
        add(dataset, "no_inflated_sdi_peak_counts", bool(noninflated), True, noninflated, "critical")
    return rows


def write_definitions(path: Path, config: dict) -> None:
    text = f"""# Stage 4 experimental spectral feature definitions

## Inputs and matching

The pipeline uses the Stage 1 Common Valid Cohorts, the exact Stage 3 legal-isomer and discriminating-ion reference, and the existing authoritative MGF files. It never uses method predictions or correctness labels for feature construction or pilot selection. The closed experimental matching tolerance is **{config['tolerance_da']} Da**.

Eligible peaks are finite, positive-m/z, positive-intensity MGF peaks. Exact duplicate m/z coordinates are merged by summing intensity. Their total intensity is the denominator for both SDI and general matched-fragment intensity fractions. Within each calculation, theoretical coordinates and experimental peaks are assigned at most once in ascending absolute mass error. Cross-isomer-compatible matches and exact assignment ties are recorded but excluded from unique evidence.

## Truth-dependent synthetic features

`observed_sdi_ion_count` counts unique `(pair, cleavage, ion series)` identities supporting the true isomer, collapsed across charge states. `observed_sdi_cleavage_count` collapses these across pairs and series to backbone cleavage positions. `observed_sdi_distinct_mz_count` counts unique assigned experimental peaks. `observed_sdi_coverage` is the observed/theoretical identity ratio over the union of true-isomer pairwise opportunities. Pairwise minimum, mean, and maximum coverage use the same identity convention; zero-denominator cases are undefined, never zero.

SDI intensity uses each assigned peak once. General fragmentation coverage is computed separately by matching the intact Stage 3 ion model for the true synthetic isomer: HCD/CID b/y and ETD c/z-radical, charges 1 through `min(2, precursor charge)`, with no neutral losses. Cleavage coverage counts a position once.

## Truth-independent isomer evidence

Each isomer receives the arithmetic mean of its pairwise observed identity coverages. Pairwise normalization prevents candidates with more theoretical ions from being automatically favored. Ranking is deterministic by score and then isomer ID. A best/second score difference no larger than **{config['tie_epsilon']}** is `tied`; missing opportunities are `insufficient_theoretical_opportunity`. The score does not access ground truth, method predictions, or correctness. Ground truth is used only for the separately named synthetic SDI and fragmentation features.

## Status and limitations

Missing spectra, unsupported Stage 3 records, inconsistent charge metadata, and unmappable true isomers are retained with `feature_status=unsupported` and an explicit reason. Generic phosphate neutral losses are excluded. The reusable candidate-score columns can be applied without truth, whereas truth-dependent synthetic diagnostics cannot.
"""
    path.write_text(text, encoding="utf-8")


def write_summary(path: Path, mode: str, features: pd.DataFrame, qc: pd.DataFrame, config: dict) -> None:
    lines = ["# Stage 4 experimental spectral evidence", "", f"Execution mode: **{mode}**.", "",
             "## Runtime configuration", "", f"- Matching tolerance: {config['tolerance_da']} Da",
             "- Peak denominator: all finite positive-m/z, positive-intensity processed peaks",
             "- Isomer score: mean pairwise identity coverage", "", "## Processing summary", ""]
    for dataset, group in features.groupby("dataset"):
        success = group.feature_status.eq("success")
        lines += [f"### {dataset}", "", f"- Input PSMs: {len(group):,}",
                  f"- Successfully processed: {int(success.sum()):,}",
                  f"- Unsupported: {int((~success).sum()):,}"]
        if success.any():
            for column in ["observed_sdi_coverage", "observed_sdi_intensity_fraction", "fragmentation_coverage", "isomer_evidence_margin"]:
                lines.append(f"- {column}: median {group.loc[success, column].median():.6g}")
        lines.append("")
    failures = qc.loc[~qc.passed.astype(bool)]
    lines += ["## Runtime validation", "", f"- Checks: {len(qc)}; failed: {len(failures)}.", "",
              "## Outputs and limitations", "",
              "Tables include every selected input PSM; detailed match and isomer-score tables are gzip compressed. These features describe matched experimental evidence and do not establish a causal mechanism or guarantee correct localization.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def diagnostic_figures(features: pd.DataFrame, output: Path) -> None:
    valid = features.loc[features.feature_status.eq("success")].copy()
    if valid.empty:
        return
    sns.set_theme(style="whitegrid", context="talk")
    melted = valid.melt(id_vars=["dataset"], value_vars=["observed_sdi_coverage", "observed_sdi_intensity_fraction", "fragmentation_coverage"],
                        var_name="feature", value_name="value").dropna()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for axis, (feature, group) in zip(axes, melted.groupby("feature", sort=False)):
        sns.ecdfplot(data=group, x="value", hue="dataset", ax=axis)
        axis.set_title(feature.replace("_", " ").title())
        axis.set_xlim(0, 1)
    fig.tight_layout(); fig.savefig(output / "Fig_experimental_evidence_distributions.png", dpi=300); fig.savefig(output / "Fig_experimental_evidence_distributions.pdf"); plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=valid, x="theoretical_sdi_opportunity", y="observed_sdi_ion_count", hue="dataset", alpha=.25, s=18, ax=axis)
    axis.set_xlabel("Theoretical SDI opportunity"); axis.set_ylabel("Observed true-isomer SDI identities")
    fig.tight_layout(); fig.savefig(output / "Fig_theoretical_vs_observed_sdi.png", dpi=300); fig.savefig(output / "Fig_theoretical_vs_observed_sdi.pdf"); plt.close(fig)
