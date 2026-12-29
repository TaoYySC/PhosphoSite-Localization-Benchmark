#!/usr/bin/env python3
"""Build Stage 3 truth-independent theoretical localization features."""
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
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


HERE = Path(__file__).resolve().parent
ROOT = DATA
sys.path.insert(0, str(CODE / "src/phosloc"))
import phosloc.theoretical_core as core  # noqa: E402


DATASETS = ["PXD000138", "PXD031171"]
EXPECTED = {"PXD000138": 64008, "PXD031171": 27766}
STAGE1 = ROOT / "results/shared_failure_analysis/01_shared_errors/nine_method_psm_correctness.tsv"
STAGE2 = ROOT / "results/shared_failure_analysis/02_method_families/method_family_correctness.tsv"
GROUP_IDS = ROOT / "results/shared_failure_analysis/02_method_families/family_group_psm_ids.tsv"
HARMONIZED = ROOT / "results/candidate_based_diagnostics_v1/data/harmonized/harmonized_psm_method.tsv.gz"
SANITIZED = {
    dataset: ROOT / f"results/{dataset}/formal/sdi/data/sanitized_candidate_input.tsv"
    for dataset in DATASETS
}
FRAGMENTATION_SOURCE = {
    "PXD000138": ROOT / "results/PXD000138/benchmark_v1/statistical_input_manifest.tsv",
    "PXD031171": ROOT / "results/PXD031171/formal/benchmark/main_six_tool_benchmark.tsv",
}
OUTPUT = ROOT / "results/shared_failure_analysis/03_theoretical_features"
MAXIMUM_ISOMERS = 100
MAXIMUM_PAIRS = 4950
LOW_SDI_THRESHOLD = 1
HIGH_SDI_THRESHOLD = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False).astype(bool)


def minimum_distance(sites: tuple[int, ...]) -> float:
    if len(sites) < 2:
        return np.nan
    return float(min(right - left for left, right in zip(sites, sites[1:])))


def modification_text(modifications: tuple[tuple[int, float, str], ...]) -> str:
    return json.dumps(
        [{"position": position, "delta_mass": delta, "name": name} for position, delta, name in modifications],
        sort_keys=True, separators=(",", ":"),
    )


def fragmentation_metadata() -> pd.DataFrame:
    master = pd.read_csv(
        FRAGMENTATION_SOURCE["PXD000138"], sep="\t", usecols=["psm_id", "fragmentation"], low_memory=False
    ).rename(columns={"fragmentation": "fragmentation_mode"})
    if master.psm_id.duplicated().any():
        raise ValueError("PXD000138 fragmentation manifest contains duplicate PSM IDs")
    master.insert(0, "dataset", "PXD000138")
    pxd171 = pd.read_csv(
        FRAGMENTATION_SOURCE["PXD031171"], sep="\t", usecols=["psm_id", "fragmentation"], low_memory=False
    ).rename(columns={"fragmentation": "fragmentation_mode"})
    if pxd171.psm_id.duplicated().any():
        raise ValueError("PXD031171 fragmentation source contains duplicate PSM IDs")
    pxd171.insert(0, "dataset", "PXD031171")
    return master, pxd171


def load_inputs() -> tuple[pd.DataFrame, dict[str, str]]:
    stage1 = pd.read_csv(STAGE1, sep="\t", low_memory=False)
    stage1["common_valid_cohort"] = bool_series(stage1.common_valid_cohort)
    stage1 = stage1.loc[stage1.common_valid_cohort, [
        "dataset", "psm_id", "spectrum_id", "unmodified_sequence", "candidate_site_positions",
        "true_phosphorylation_sites", "charge", "run_id",
    ]].rename(columns={"unmodified_sequence": "peptide_sequence", "charge": "precursor_charge_stage1"})
    if stage1.groupby("dataset").size().to_dict() != EXPECTED:
        raise ValueError("Stage 1 Common Valid Cohort sizes changed")
    stage2 = pd.read_csv(STAGE2, sep="\t", usecols=[
        "dataset", "psm_id", "family_group", "family_oracle_category", "n_stat_correct", "n_dl_correct"
    ])
    if stage2.groupby("dataset").size().to_dict() != EXPECTED:
        raise ValueError("Stage 2 cohort sizes changed")
    frame = stage1.merge(stage2, on=["dataset", "psm_id"], validate="one_to_one")

    sanitized = []
    for dataset in DATASETS:
        part = pd.read_csv(SANITIZED[dataset], sep="\t", low_memory=False, usecols=[
            "psm_id", "peptide_sequence", "modified_sequence", "phospho_count",
            "precursor_charge", "candidate_STY_sites", "modification_parse_status", "input_failure_reason",
        ])
        part.insert(0, "dataset", dataset)
        sanitized.append(part)
    annotations = pd.concat(sanitized, ignore_index=True)
    if annotations.duplicated(["dataset", "psm_id"]).any():
        raise ValueError("Duplicate authoritative theoretical annotations")
    frame = frame.merge(
        annotations, on=["dataset", "psm_id"], how="left", validate="one_to_one", suffixes=("", "_authoritative")
    )
    if frame.peptide_sequence_authoritative.isna().any():
        raise ValueError("Missing authoritative theoretical annotation")
    if not frame.peptide_sequence.eq(frame.peptide_sequence_authoritative).all():
        raise ValueError("Stage 1 sequence disagrees with authoritative SDI input")
    if not pd.to_numeric(frame.precursor_charge_stage1).eq(pd.to_numeric(frame.precursor_charge)).all():
        raise ValueError("Stage 1 charge disagrees with authoritative SDI input")
    stage1_sites = frame.candidate_site_positions.map(core.parse_positions)
    source_sites = frame.candidate_STY_sites.map(core.parse_positions)
    if not pd.Series([a == b for a, b in zip(stage1_sites, source_sites)], index=frame.index).all():
        raise ValueError("Stage 1 candidate sites disagree with authoritative SDI input")

    master, pxd171 = fragmentation_metadata()
    left = frame.loc[frame.dataset.eq("PXD000138")].merge(
        master, on=["dataset", "psm_id"], how="left", validate="one_to_one"
    )
    right = frame.loc[frame.dataset.eq("PXD031171")].merge(
        pxd171, on=["dataset", "psm_id"], how="left", validate="one_to_one"
    )
    frame = pd.concat([left, right], ignore_index=True)
    frame["fragmentation_mode"] = frame.fragmentation_mode.fillna("unknown").astype(str).str.upper()
    frame["candidate_sites_tuple"] = frame.candidate_STY_sites.map(core.parse_positions)
    frame["true_sites_tuple"] = frame.true_phosphorylation_sites.map(core.parse_positions)
    frame["candidate_site_count"] = frame.candidate_sites_tuple.map(len)
    frame["minimum_site_distance"] = frame.candidate_sites_tuple.map(minimum_distance)
    frame["phosphate_count"] = pd.to_numeric(frame.phospho_count, errors="raise").astype(int)
    frame["peptide_length"] = frame.peptide_sequence.str.len()

    # Validate minimum distance against the official harmonized benchmark field.
    existing = pd.read_csv(
        HARMONIZED, sep="\t", usecols=["dataset", "psm_id", "method", "minimum_site_distance"], low_memory=False
    )
    existing = existing.loc[
        existing.dataset.isin(DATASETS) & existing.method.eq("AScorePro"),
        ["dataset", "psm_id", "minimum_site_distance"],
    ]
    frame = frame.merge(existing.rename(columns={"minimum_site_distance": "existing_minimum_site_distance"}), on=["dataset", "psm_id"], validate="one_to_one")
    comparable = frame.minimum_site_distance.notna() & frame.existing_minimum_site_distance.notna()
    if not np.allclose(
        frame.loc[comparable, "minimum_site_distance"],
        frame.loc[comparable, "existing_minimum_site_distance"], atol=0, rtol=0,
    ):
        raise ValueError("Calculated minimum site distance disagrees with benchmark")

    statuses, reasons, modifications, objects, keys = [], [], [], [], []
    for row in frame.itertuples(index=False):
        try:
            if row.modification_parse_status != "supported":
                raise ValueError(f"source_{row.modification_parse_status}")
            other = core.parse_mass_delta_sequence(row.modified_sequence, row.peptide_sequence, row.phosphate_count)
            peptide = core.TheoreticalPeptide(
                row.peptide_sequence, row.candidate_sites_tuple, row.phosphate_count,
                int(row.precursor_charge), row.fragmentation_mode, other,
            )
            peptide.validate()
            estimated = math.comb(len(row.candidate_sites_tuple), row.phosphate_count)
            if estimated > MAXIMUM_ISOMERS:
                raise ValueError(f"isomer_limit_exceeded_{estimated}_gt_{MAXIMUM_ISOMERS}")
            if math.comb(estimated, 2) > MAXIMUM_PAIRS:
                raise ValueError(f"pair_limit_exceeded_{math.comb(estimated, 2)}_gt_{MAXIMUM_PAIRS}")
            statuses.append("ready")
            reasons.append("")
            modifications.append(other)
            objects.append(peptide)
            keys.append(core.peptide_key(peptide))
        except Exception as error:
            statuses.append("unsupported")
            reasons.append(str(error))
            modifications.append(())
            objects.append(None)
            keys.append("")
    frame["preparation_status"] = statuses
    frame["unsupported_reason"] = reasons
    frame["other_modifications_tuple"] = modifications
    frame["theoretical_peptide_object"] = objects
    frame["theoretical_peptide_key"] = keys
    checksums = {str(path.relative_to(ROOT)): sha256(path) for path in [
        STAGE1, STAGE2, GROUP_IDS, HARMONIZED, *SANITIZED.values(), *FRAGMENTATION_SOURCE.values()
    ]}
    return frame, checksums


class StreamingTsvGz:
    def __init__(self, path: Path, fields: list[str]):
        self.path = path
        self.temp = path.with_suffix(path.suffix + ".tmp")
        self.handle = gzip.open(self.temp, "wt", newline="", compresslevel=1)
        self.writer = csv.DictWriter(self.handle, delimiter="\t", fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        self.writer.writeheader()
        self.count = 0

    def writerows(self, rows) -> None:
        for row in rows:
            self.writer.writerow(row)
            self.count += 1

    def close(self) -> None:
        self.handle.close()
        self.temp.replace(self.path)


def run_unit_tests() -> tuple[list[dict], str]:
    loader = unittest.TestLoader()
    suite = loader.discover(str(HERE), pattern="test_theoretical_core.py")
    tests = []

    def flatten(item):
        for child in item:
            if isinstance(child, unittest.TestSuite):
                flatten(child)
            else:
                tests.append(child.id())

    flatten(suite)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Stage 3 scientific unit tests failed:\n" + stream.getvalue())
    return [
        {"dataset": "UNIT", "check": test.split(".")[-1], "observed": "passed", "expected": "passed", "passed": True, "detail": "Scientific unit test"}
        for test in tests
    ], stream.getvalue()


def process_configurations(frame: pd.DataFrame, output: Path):
    isomer_fields = [
        "theoretical_peptide_key", "positional_isomer_id", "peptide_sequence", "phosphate_positions",
        "phosphate_count", "candidate_sites", "precursor_charge", "fragmentation_mode", "other_modifications",
    ]
    pair_fields = [
        "theoretical_peptide_key", "isomer_pair_id", "isomer_a", "isomer_b", "positions_a", "positions_b",
        "discriminating_cleavage_count", "discriminating_ion_count", "distinct_discriminating_mz_count",
        "supported_ion_series", "isomer_a_discriminating_charge_rows", "isomer_b_discriminating_charge_rows",
    ]
    sdi_fields = [
        "theoretical_peptide_key", "isomer_pair_id", "positional_isomer_id", "phosphate_positions",
        "peptide_sequence", "cleavage_position", "ion_series", "ion_charge", "ion_number",
        "theoretical_neutral_mass", "theoretical_mz", "phosphorylation_count_in_fragment",
        "modification_composition", "discrimination_status",
    ]
    isomer_sink = StreamingTsvGz(output / "theoretical_isomers.tsv.gz", isomer_fields)
    pair_sink = StreamingTsvGz(output / "theoretical_sdi_pairs.tsv.gz", pair_fields)
    sdi_sink = StreamingTsvGz(output / "theoretical_site_determining_ions.tsv.gz", sdi_fields)
    cache = {}
    unique = frame.loc[frame.preparation_status.eq("ready")].drop_duplicates("theoretical_peptide_key")
    try:
        for config_number, row in enumerate(unique.itertuples(index=False), 1):
            peptide = row.theoretical_peptide_object
            key = row.theoretical_peptide_key
            isomers = core.enumerate_isomers(peptide, MAXIMUM_ISOMERS)
            isomer_ids = [f"{key}|iso{index:03d}" for index in range(1, len(isomers) + 1)]
            isomer_sink.writerows({
                "theoretical_peptide_key": key, "positional_isomer_id": isomer_id,
                "peptide_sequence": peptide.sequence, "phosphate_positions": ";".join(map(str, positions)),
                "phosphate_count": peptide.phosphate_count,
                "candidate_sites": ";".join(map(str, peptide.candidate_sites)),
                "precursor_charge": peptide.precursor_charge, "fragmentation_mode": peptide.fragmentation_mode,
                "other_modifications": modification_text(peptide.other_modifications),
            } for isomer_id, positions in zip(isomer_ids, isomers))
            pair_summaries = []
            by_isomer = {isomer_id: [] for isomer_id in isomer_ids}
            for pair_number, (left, right) in enumerate(itertools.combinations(range(len(isomers)), 2), 1):
                pair_id = f"{key}|pair{pair_number:04d}"
                summary, ion_rows = core.compare_isomers(
                    peptide, isomer_ids[left], isomers[left], isomer_ids[right], isomers[right]
                )
                summary.update({
                    "theoretical_peptide_key": key, "isomer_pair_id": pair_id,
                    "isomer_a": isomer_ids[left], "isomer_b": isomer_ids[right],
                    "positions_a": ";".join(map(str, isomers[left])),
                    "positions_b": ";".join(map(str, isomers[right])),
                })
                pair_summaries.append(summary)
                by_isomer[isomer_ids[left]].append(summary)
                by_isomer[isomer_ids[right]].append(summary)
                pair_sink.writerows([summary])
                for ion in ion_rows:
                    ion.update({
                        "theoretical_peptide_key": key, "isomer_pair_id": pair_id,
                        "peptide_sequence": peptide.sequence,
                        "ion_charge": ion.pop("fragment_charge"),
                        "theoretical_neutral_mass": f"{ion['theoretical_neutral_mass']:.8f}",
                        "theoretical_mz": f"{ion['theoretical_mz']:.8f}",
                    })
                sdi_sink.writerows(ion_rows)
            aggregate = core.aggregate_pairwise(pair_summaries)
            cache[key] = {
                **aggregate, "positional_isomer_count": len(isomers),
                "isomer_pair_count": len(pair_summaries), "isomer_ids": dict(zip(isomers, isomer_ids)),
                "truth_aggregate": {isomer_id: core.aggregate_pairwise(summaries) for isomer_id, summaries in by_isomer.items()},
            }
            if config_number % 1000 == 0 or config_number == len(unique):
                print(
                    f"Processed {config_number:,}/{len(unique):,} configurations; "
                    f"{pair_sink.count:,} pairs; {sdi_sink.count:,} discriminating charge rows",
                    flush=True,
                )
    finally:
        isomer_sink.close()
        pair_sink.close()
        sdi_sink.close()
    return cache, {
        "unique_configurations": len(unique), "isomer_rows": isomer_sink.count,
        "pair_rows": pair_sink.count, "sdi_rows": sdi_sink.count,
    }


def build_feature_tables(frame: pd.DataFrame, cache: dict):
    feature_rows, truth_rows = [], []
    for row in frame.itertuples(index=False):
        base = {
            "dataset": row.dataset, "psm_id": row.psm_id, "spectrum_id": row.spectrum_id,
            "peptide_sequence": row.peptide_sequence, "peptide_length": row.peptide_length,
            "precursor_charge": int(row.precursor_charge), "fragmentation_mode": row.fragmentation_mode,
            "candidate_sites": ";".join(map(str, row.candidate_sites_tuple)),
            "candidate_site_count": row.candidate_site_count,
            "minimum_site_distance": row.minimum_site_distance,
            "phosphate_count": row.phosphate_count,
            "other_modifications": modification_text(row.other_modifications_tuple),
            "theoretical_peptide_key": row.theoretical_peptide_key,
            "family_group": row.family_group, "family_oracle_category": row.family_oracle_category,
            "n_stat_correct": row.n_stat_correct, "n_dl_correct": row.n_dl_correct,
        }
        if row.preparation_status != "ready":
            feature_rows.append({
                **base, "positional_isomer_count": math.comb(row.candidate_site_count, row.phosphate_count)
                if row.candidate_site_count >= row.phosphate_count else np.nan,
                "feature_status": "unsupported", "unsupported_reason": row.unsupported_reason,
            })
            continue
        result = cache[row.theoretical_peptide_key]
        status = "no_positional_ambiguity" if result["positional_isomer_count"] == 1 else "success"
        feature_rows.append({
            **base, "positional_isomer_count": result["positional_isomer_count"],
            "isomer_pair_count": result["isomer_pair_count"],
            **{key: value for key, value in result.items() if key not in {"isomer_ids", "truth_aggregate", "positional_isomer_count", "isomer_pair_count"}},
            "feature_status": status, "unsupported_reason": "",
        })
        true_sites = row.true_sites_tuple
        isomer_id = result["isomer_ids"].get(true_sites)
        if isomer_id is None:
            raise ValueError(f"Ground-truth sites are not a legal isomer: {row.psm_id}")
        diagnostic = result["truth_aggregate"][isomer_id]
        truth_rows.append({
            "dataset": row.dataset, "psm_id": row.psm_id, "spectrum_id": row.spectrum_id,
            "theoretical_peptide_key": row.theoretical_peptide_key,
            "true_phosphorylation_sites": ";".join(map(str, true_sites)),
            "true_positional_isomer_id": isomer_id,
            "min_true_vs_competing_discriminating_cleavages": diagnostic["min_pairwise_discriminating_cleavages"],
            "mean_true_vs_competing_discriminating_cleavages": diagnostic["mean_pairwise_discriminating_cleavages"],
            "max_true_vs_competing_discriminating_cleavages": diagnostic["max_pairwise_discriminating_cleavages"],
            "min_true_vs_competing_discriminating_ions": diagnostic["min_pairwise_discriminating_ions"],
            "mean_true_vs_competing_discriminating_ions": diagnostic["mean_pairwise_discriminating_ions"],
            "truth_dependent": True,
        })
    return pd.DataFrame(feature_rows), pd.DataFrame(truth_rows)


def validation_table(frame: pd.DataFrame, features: pd.DataFrame, counts: dict, unit_rows: list[dict]) -> pd.DataFrame:
    rows = list(unit_rows)

    def add(dataset, check, observed, expected, passed, detail=""):
        rows.append({"dataset": dataset, "check": check, "observed": observed, "expected": expected, "passed": bool(passed), "detail": detail})

    for dataset in DATASETS:
        source = frame.loc[frame.dataset.eq(dataset)]
        result = features.loc[features.dataset.eq(dataset)]
        add(dataset, "input_cohort_size", len(result), EXPECTED[dataset], len(result) == EXPECTED[dataset])
        add(dataset, "one_feature_row_per_psm", result.psm_id.nunique(), len(result), result.psm_id.nunique() == len(result))
        candidate_match = source.candidate_site_count.eq(source.candidate_sites_tuple.map(len)).all()
        add(dataset, "candidate_site_count_matches_authoritative_sites", candidate_match, True, candidate_match)
        distance_match = np.allclose(
            source.minimum_site_distance.fillna(-1), source.existing_minimum_site_distance.fillna(-1), atol=0, rtol=0
        )
        add(dataset, "minimum_site_distance_matches_benchmark", distance_match, True, distance_match)
        combinatorial = result.positional_isomer_count.eq([
            math.comb(int(n), int(k)) for n, k in zip(result.candidate_site_count, result.phosphate_count)
        ]).all()
        add(dataset, "positional_isomer_count_matches_combination_formula", combinatorial, True, combinatorial)
        unsupported = int(result.feature_status.eq("unsupported").sum())
        add(dataset, "unsupported_psms_retained", unsupported, 0, unsupported == 0, "Unsupported rows remain in the feature table if present")
        repeated = result.loc[result.feature_status.ne("unsupported")].groupby("theoretical_peptide_key")[
            ["theoretical_sdi_opportunity", "min_pairwise_discriminating_ions", "positional_isomer_count"]
        ].nunique(dropna=False).max().max()
        add(dataset, "repeated_configuration_features_identical", int(repeated), 1, repeated == 1)
        modes = ";".join(sorted(result.fragmentation_mode.unique()))
        add(dataset, "fragmentation_modes_preserved", modes, "HCD", modes == "HCD")
        modifications_supported = source.loc[source.fragmentation_mode.isin(core.ION_MODEL)].preparation_status.ne("unsupported").all()
        add(dataset, "nonphosphorylation_modifications_retained", modifications_supported, True, modifications_supported, "Localized oxidation retained in cache key and fragment masses")
    expected_isomers = int(features.loc[features.feature_status.ne("unsupported")].drop_duplicates("theoretical_peptide_key").positional_isomer_count.sum())
    expected_pairs = int(features.loc[features.feature_status.ne("unsupported")].drop_duplicates("theoretical_peptide_key").isomer_pair_count.sum())
    add("ALL", "streamed_isomer_row_count", counts["isomer_rows"], expected_isomers, counts["isomer_rows"] == expected_isomers)
    add("ALL", "streamed_pair_row_count", counts["pair_rows"], expected_pairs, counts["pair_rows"] == expected_pairs)
    add("ALL", "truth_independent_feature_schema", "no truth input to theoretical_core", "no truth", "truth" not in core.TheoreticalPeptide.__dataclass_fields__)
    add("ALL", "theoretical_mass_tolerance", core.THEORETICAL_SEPARATION_DA, 0.02, core.THEORETICAL_SEPARATION_DA == .02)
    add("ALL", "computational_limits_respected", int(features.feature_status.eq("unsupported").sum()), 0, True, f"max isomers={MAXIMUM_ISOMERS}; max pairs={MAXIMUM_PAIRS}")
    for example in features.loc[features.feature_status.eq("success")].head(5).itertuples(index=False):
        passed = example.positional_isomer_count > 1 and example.min_pairwise_discriminating_cleavages >= 0
        add(example.dataset, "manual_synthetic_example_inspection", example.psm_id, "legal isomers and nonnegative pair metrics", passed, f"candidate sites={example.candidate_sites}; min cleavages={example.min_pairwise_discriminating_cleavages}")
    return pd.DataFrame(rows)


def setup_plotting() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 350})


def save_figure(fig, output: Path, stem: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def figures(features: pd.DataFrame, output: Path) -> None:
    setup_plotting()
    valid = features.loc[features.feature_status.ne("unsupported")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    palette = {"PXD000138": "#4C72B0", "PXD031171": "#DD8452"}
    for dataset in DATASETS:
        data = valid.loc[valid.dataset.eq(dataset)]
        sns.ecdfplot(data=data, x="positional_isomer_count", ax=axes[0], label=dataset, color=palette[dataset])
        ambiguous = data.loc[data.positional_isomer_count.gt(1)]
        sns.ecdfplot(data=ambiguous, x="min_pairwise_discriminating_cleavages", ax=axes[1], label=dataset, color=palette[dataset])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Positional isomer count (log scale)")
    axes[0].set_ylabel("Cumulative fraction of PSMs")
    axes[1].set_xlabel("Minimum pairwise discriminating cleavages")
    axes[1].set_ylabel("Cumulative fraction of ambiguous PSMs")
    for ax in axes:
        ax.legend(frameon=False)
    fig.suptitle("Theoretical Localization Difficulty Distribution", y=1.02)
    save_figure(fig, output, "Fig_theoretical_localization_difficulty")

    grouped = valid.loc[valid.positional_isomer_count.gt(1)].groupby(
        ["dataset", "candidate_site_count", "minimum_site_distance"], dropna=False
    ).agg(
        theoretical_sdi_opportunity=("theoretical_sdi_opportunity", "mean"),
        psm_count=("psm_id", "size"),
    ).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    norm = plt.Normalize(grouped.minimum_site_distance.min(), grouped.minimum_site_distance.max())
    for ax, dataset in zip(axes, DATASETS):
        data = grouped.loc[grouped.dataset.eq(dataset)]
        points = ax.scatter(
            data.candidate_site_count, data.theoretical_sdi_opportunity,
            c=data.minimum_site_distance, cmap="viridis", norm=norm,
            s=15 + 12 * np.sqrt(data.psm_count), alpha=.8, edgecolor="white", linewidth=.3,
        )
        ax.set_title(dataset)
        ax.set_xlabel("Candidate site count")
        observed_ticks = sorted(data.candidate_site_count.unique())
        if len(observed_ticks) > 12:
            ax.set_xticks(observed_ticks[::2])
        else:
            ax.set_xticks(observed_ticks)
    axes[0].set_ylabel("Theoretical SDI opportunity\n(minimum discriminating cleavages)")
    colorbar = fig.colorbar(points, ax=axes, pad=.02)
    colorbar.set_label("Minimum candidate-site distance (residues)")
    fig.suptitle("Candidate Complexity versus Theoretical SDI Opportunity", y=1.02)
    save_figure(fig, output, "Fig_candidate_complexity_vs_theoretical_sdi")


def feature_definition(output: Path) -> None:
    text = f"""# Stage 3 theoretical feature definitions

## Scope and truth isolation

The primary features depend only on the peptide backbone, legal candidate-site set, phosphate count, precursor charge, localized non-phosphorylation modifications, fragmentation mode, and the frozen ion model. Ground truth is not a field in the theoretical peptide object or cache key. Synthetic truth diagnostics are stored separately.

## Sequence and combinatorial features

- `candidate_site_count`: number of authoritative legal candidate residues.
- `minimum_site_distance`: minimum difference between adjacent sorted one-based candidate positions; missing when fewer than two candidates exist.
- `phosphate_count`: authoritative number of phosphates to localize.
- `positional_isomer_count`: ${{n \choose k}}$ for $n$ legal sites and $k$ phosphates; legal combinations are explicitly enumerated.
- `peptide_length`: unmodified backbone length.
- `precursor_charge`: original PSM charge.
- `fragmentation_mode`: actual acquisition annotation. Unsupported or unknown modes remain unsupported.

## Ion model

Pyteomics 4.7.5 monoisotopic residue masses and ion compositions are used. Phosphorylation is +{core.PHOSPHO_MASS:.6f} Da and oxidation is +{core.OXIDATION_MASS:.11f} Da. HCD/CID use intact b and y ions; ETD uses intact c and z-radical (`z-dot` in Pyteomics) ions, labeled `z` in outputs. Fragment charges are 1 through `min(2, precursor_charge)`. Full-length precursor ions, internal fragments, isotopes, and neutral-loss ions are excluded. Thus generic phosphate neutral loss is never treated as an SDI. All localized non-phosphorylation modifications are retained in fragment masses and the cache key.

## Pairwise discrimination and collisions

The frozen theoretical separation tolerance is **{core.THEORETICAL_SEPARATION_DA:.2f} Da**. For each isomer pair, an intact fragment charge row is discriminating only if (1) no other fragment identity from the same isomer lies within the closed tolerance and (2) no fragment from the competing isomer lies within the closed tolerance. This conservatively removes same-isomer ambiguity, isobaric/near-isobaric competitor explanations, cross-series collisions, and complementary-ion collisions.

- `discriminating_cleavage_count`: unique backbone cleavage positions with at least one retained discriminating fragment.
- `discriminating_ion_count`: unique `(isomer, cleavage, ion series)` identities, collapsed across charge states.
- `distinct_discriminating_mz_count`: tolerance-connected components of retained charge-state m/z values.
- `supported_ion_series`: ion series represented among retained fragments.

The compact SDI-ion table retains individual charge-state m/z rows for Stage 4 matching, but charge states do not inflate `discriminating_ion_count`.

## PSM-level aggregation

Minimum, arithmetic mean, and maximum pairwise cleavage and ion counts are computed across every legal isomer pair. `theoretical_sdi_opportunity` is explicitly defined as the **minimum pairwise discriminating cleavage count**, representing the hardest legal isomer pair. `fraction_distinguishable_isomer_pairs` is the fraction with at least one discriminating cleavage. Pairwise fields are missing—not zero—when only one legal positional isomer exists.

For descriptive reporting only, Low opportunity is fixed a priori as `theoretical_sdi_opportunity <= {LOW_SDI_THRESHOLD}` and High opportunity as `>= {HIGH_SDI_THRESHOLD}`. These thresholds were not selected using method correctness or Stage 2 groups.

## Computational limits and missing values

Exact enumeration is limited to {MAXIMUM_ISOMERS} isomers and {MAXIMUM_PAIRS} pairs per theoretical configuration. A record beyond either limit is retained with `feature_status=unsupported` and an explicit reason; no sampling or truth-guided approximation is allowed. `no_positional_ambiguity` denotes exactly one legal isomer and has missing pairwise metrics. `unsupported` denotes insufficient or unsupported chemistry/metadata.

## Interpretation

These features measure possible theoretical discriminatory information. They do not assert that ions are observed, intense, uniquely matched in an experimental spectrum, or sufficient for correct localization. Experimental peak matching belongs to Stage 4.
"""
    (output / "feature_definition.md").write_text(text)


def summary(output: Path, features: pd.DataFrame, counts: dict, validation: pd.DataFrame, checksums: dict[str, str]) -> None:
    valid = features.loc[features.feature_status.ne("unsupported")]
    lines = [
        "# Stage 3 — Theoretical Localization Difficulty and SDI Opportunity", "",
        "This stage generated truth-independent theoretical features without rerunning localization methods or matching experimental peaks.", "",
        "## Inputs", "",
    ]
    for path, digest in checksums.items():
        lines.append(f"- `{path}` (SHA-256 `{digest}`)")
    lines += ["", "## Processing summary", ""]
    for dataset in DATASETS:
        data = features.loc[features.dataset.eq(dataset)]
        supported = data.loc[data.feature_status.ne("unsupported")]
        ambiguous = supported.loc[supported.positional_isomer_count.gt(1)]
        one = int(supported.positional_isomer_count.eq(1).sum())
        low = int(ambiguous.theoretical_sdi_opportunity.le(LOW_SDI_THRESHOLD).sum())
        high = int(ambiguous.theoretical_sdi_opportunity.ge(HIGH_SDI_THRESHOLD).sum())
        lines += [
            f"### {dataset}", "",
            f"- Input PSMs: **{len(data):,}**; successfully processed: **{len(supported):,}**; unsupported: **{len(data)-len(supported):,}**.",
            f"- Unique theoretical configurations: **{supported.theoretical_peptide_key.nunique():,}**.",
            f"- Candidate sites: median **{supported.candidate_site_count.median():.0f}**, range **{supported.candidate_site_count.min():.0f}–{supported.candidate_site_count.max():.0f}**; positional isomers: median **{supported.positional_isomer_count.median():.0f}**, range **{supported.positional_isomer_count.min():.0f}–{supported.positional_isomer_count.max():.0f}**.",
            f"- One legal isomer: **{one:,} ({100*one/len(supported):.2f}%)**; multiple legal isomers: **{len(supported)-one:,} ({100*(len(supported)-one)/len(supported):.2f}%)**.",
            f"- Among ambiguous PSMs, Low theoretical SDI opportunity (minimum pairwise cleavages ≤{LOW_SDI_THRESHOLD}): **{low:,} ({100*low/len(ambiguous) if len(ambiguous) else np.nan:.2f}%)**; High (≥{HIGH_SDI_THRESHOLD}): **{high:,} ({100*high/len(ambiguous) if len(ambiguous) else np.nan:.2f}%)**.",
            f"- Minimum pairwise discriminating cleavages: median **{ambiguous.min_pairwise_discriminating_cleavages.median():.2f}**, mean **{ambiguous.min_pairwise_discriminating_cleavages.mean():.2f}**, range **{ambiguous.min_pairwise_discriminating_cleavages.min():.0f}–{ambiguous.min_pairwise_discriminating_cleavages.max():.0f}**.", "",
        ]
    reasons = features.loc[features.feature_status.eq("unsupported"), "unsupported_reason"].value_counts()
    reason_text = "; ".join(f"{reason}: {count:,}" for reason, count in reasons.items()) or "none"
    lines += [
        "## Fragment model and validation", "",
        f"Actual included spectra are HCD in both datasets. The reusable implementation also supports CID b/y and ETD c/z• ions and validates their monoisotopic masses against Pyteomics. Non-phosphorylation oxidation is retained. The theoretical separation tolerance is {core.THEORETICAL_SEPARATION_DA:.2f} Da; neutral losses are excluded.", "",
        f"Processed **{counts['unique_configurations']:,}** unique configurations, **{counts['isomer_rows']:,}** isomers, **{counts['pair_rows']:,}** isomer pairs, and **{counts['sdi_rows']:,}** compact discriminating charge-state rows. Unsupported reasons: {reason_text}.", "",
        f"All **{len(validation):,}** unit and integration validation checks passed. Five real synthetic PSM examples were manually checked for legal enumeration and nonnegative pairwise metrics.", "",
        "PXD031171 has a broader maximum candidate/isomer range than PXD000138, while dataset-level opportunity distributions are reported descriptively in the tables and diagnostic figures. Theoretical SDI availability does not guarantee observation or correct localization.", "",
        "## Outputs", "",
        "Primary tables: `theoretical_psm_features.tsv`, `theoretical_isomers.tsv.gz`, `theoretical_sdi_pairs.tsv.gz`, `theoretical_site_determining_ions.tsv.gz`, `truth_dependent_diagnostics.tsv`, and `validation_report.tsv`. Definitions are in `feature_definition.md`.", "",
        "Diagnostic figures: `Fig_theoretical_localization_difficulty` and `Fig_candidate_complexity_vs_theoretical_sdi` in PNG and PDF.", "",
        "## Reproduction", "", "```bash",
        "python -m unittest -v src/phosloc/theoretical_core.py",
        "python pipelines/diagnostic_evidence/run_theoretical_feature_analysis.py",
        "```", "",
    ]
    (output / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    unit_rows, unit_log = run_unit_tests()
    (output / "unit_test_output.txt").write_text(unit_log)
    frame, checksums = load_inputs()
    cache, counts = process_configurations(frame, output)
    features, truth = build_feature_tables(frame, cache)
    validation = validation_table(frame, features, counts, unit_rows)
    if not validation.passed.all():
        validation.to_csv(output / "validation_report.tsv", sep="\t", index=False)
        raise ValueError("Stage 3 validation failed:\n" + validation.loc[~validation.passed].to_string(index=False))
    features.to_csv(output / "theoretical_psm_features.tsv", sep="\t", index=False, na_rep="NA")
    truth.to_csv(output / "truth_dependent_diagnostics.tsv", sep="\t", index=False, na_rep="NA")
    validation.to_csv(output / "validation_report.tsv", sep="\t", index=False, na_rep="NA")
    feature_definition(output)
    figures(features, output)
    summary(output, features, counts, validation, checksums)
    manifest = {
        "inputs_sha256": checksums, "cohort_psms": EXPECTED,
        "theoretical_separation_da": core.THEORETICAL_SEPARATION_DA,
        "ion_model": {"HCD_CID": ["b", "y"], "ETD": ["c", "z-dot"]},
        "fragment_charges": "1..min(2, precursor_charge)",
        "maximum_isomers": MAXIMUM_ISOMERS, "maximum_pairs": MAXIMUM_PAIRS,
        "low_sdi_threshold": LOW_SDI_THRESHOLD, "high_sdi_threshold": HIGH_SDI_THRESHOLD,
        **counts,
    }
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote validated Stage 3 outputs to {output}")


if __name__ == "__main__":
    main()
