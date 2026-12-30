"""Load the primary theoretical-feature cohort without correctness filtering."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd


SPECTRUM_RE = re.compile(r"^(PXD\d+):([^:]+)\.raw:scan=(\d+)$")
PRIMARY_DATASETS = ("PXD000138", "PXD031171")
TRUTH_SOURCES = (
    "results/unified_strict_accuracy/figure1/plot_data/input_psms.parquet",
    "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm/plot_data/input_psms.parquet",
    "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet",
)


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def _load_truth(root: Path) -> pd.DataFrame:
    for relative in TRUTH_SOURCES:
        path = root / relative
        if path.is_file():
            truth = pd.read_parquet(path, columns=["dataset", "psm_id", "spectrum_id", "truth_sites"])
            truth = truth.loc[truth.dataset.isin(PRIMARY_DATASETS)].drop_duplicates(["dataset", "psm_id"])
            if not truth.empty:
                return truth.rename(columns={"truth_sites": "true_phosphorylation_sites"})
    raise FileNotFoundError("primary truth annotations were not found under PHOSLOC_DATA")


def load_psms(root: Path) -> pd.DataFrame:
    stage3_path = root / "results/shared_failure_analysis/03_theoretical_features/theoretical_psm_features.tsv"
    features = pd.read_csv(stage3_path, sep="\t", dtype={"spectrum_id": str}, low_memory=False)
    truth = _load_truth(root)
    _require_columns(features, {
        "dataset", "psm_id", "spectrum_id", "peptide_sequence", "precursor_charge",
        "fragmentation_mode", "candidate_sites", "phosphate_count", "other_modifications",
        "theoretical_peptide_key", "feature_status", "positional_isomer_count",
        "theoretical_sdi_opportunity",
    }, "Stage 3 PSM features")
    frame = features.merge(truth, on=["dataset", "psm_id", "spectrum_id"], how="left", validate="one_to_one")
    if frame.true_phosphorylation_sites.isna().any():
        raise ValueError("Stage 3 rows do not map one-to-one to primary truth records")
    if frame.duplicated(["dataset", "psm_id"]).any():
        raise ValueError("duplicate canonical PSM identifiers")
    parsed = frame.spectrum_id.map(SPECTRUM_RE.fullmatch)
    if parsed.isna().any():
        example = frame.loc[parsed.isna(), "spectrum_id"].iloc[0]
        raise ValueError(f"unsupported canonical spectrum_id: {example}")
    frame["raw_stem"] = parsed.map(lambda match: match.group(2))
    frame["scan_number"] = parsed.map(lambda match: int(match.group(3)))
    frame["raw_file"] = frame.raw_stem + ".raw"
    if frame.empty or not frame.dataset.isin(PRIMARY_DATASETS).all():
        raise ValueError("primary theoretical-feature cohort is empty or out of scope")
    return frame


def deterministic_pilot(frame: pd.DataFrame, per_stratum: int) -> pd.DataFrame:
    """Select by acquisition/configuration strata, never by correctness labels."""
    selected = []
    strata = ["dataset", "precursor_charge", "fragmentation_mode", "phosphate_count"]
    for _, group in frame.groupby(strata, sort=True, dropna=False):
        ranked = group.assign(
            _pilot_hash=group.psm_id.map(lambda value: hashlib.sha256(str(value).encode()).hexdigest())
        ).sort_values(["_pilot_hash", "psm_id"], kind="stable")
        selected.append(ranked.head(per_stratum).drop(columns="_pilot_hash"))
    result = pd.concat(selected, ignore_index=True).sort_values(["dataset", "raw_stem", "scan_number", "psm_id"])
    if result.empty:
        raise ValueError("pilot selection is empty")
    return result.reset_index(drop=True)


def spectrum_path(root: Path, dataset: str, raw_stem: str) -> Path:
    return root / "results" / dataset / "formal" / "spectra" / raw_stem / f"{raw_stem}.mgf"


def validate_spectrum_assets(root: Path, frame: pd.DataFrame) -> list[Path]:
    paths = sorted({spectrum_path(root, row.dataset, row.raw_stem) for row in frame.itertuples()})
    missing = [path for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        preview = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(f"missing {len(missing)} authoritative MGF files: {preview}")
    return paths
