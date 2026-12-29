"""Load and validate the frozen Stage 1/3 cohorts without correctness filtering."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd


EXPECTED_COUNTS = {"PXD000138": 64008, "PXD031171": 27766}
SPECTRUM_RE = re.compile(r"^(PXD\d+):([^:]+)\.raw:scan=(\d+)$")


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def load_psms(root: Path) -> pd.DataFrame:
    stage3_path = root / "results/shared_failure_analysis/03_theoretical_features/theoretical_psm_features.tsv"
    stage1_path = root / "results/shared_failure_analysis/01_shared_errors/nine_method_psm_correctness.tsv"
    features = pd.read_csv(stage3_path, sep="\t", dtype={"spectrum_id": str}, low_memory=False)
    truth = pd.read_csv(
        stage1_path, sep="\t", usecols=["dataset", "psm_id", "spectrum_id", "true_phosphorylation_sites", "common_valid_cohort"],
        dtype={"spectrum_id": str}, low_memory=False,
    )
    _require_columns(features, {
        "dataset", "psm_id", "spectrum_id", "peptide_sequence", "precursor_charge",
        "fragmentation_mode", "candidate_sites", "phosphate_count", "other_modifications",
        "theoretical_peptide_key", "feature_status", "positional_isomer_count",
        "theoretical_sdi_opportunity",
    }, "Stage 3 PSM features")
    truth = truth.loc[truth.common_valid_cohort.astype(str).str.lower().eq("true")].drop(columns="common_valid_cohort")
    frame = features.merge(truth, on=["dataset", "psm_id", "spectrum_id"], how="left", validate="one_to_one")
    if frame.true_phosphorylation_sites.isna().any():
        raise ValueError("Stage 3 rows do not map one-to-one to Stage 1 truth records")
    if frame.duplicated(["dataset", "psm_id"]).any():
        raise ValueError("duplicate canonical PSM identifiers")
    parsed = frame.spectrum_id.map(SPECTRUM_RE.fullmatch)
    if parsed.isna().any():
        example = frame.loc[parsed.isna(), "spectrum_id"].iloc[0]
        raise ValueError(f"unsupported canonical spectrum_id: {example}")
    frame["raw_stem"] = parsed.map(lambda match: match.group(2))
    frame["scan_number"] = parsed.map(lambda match: int(match.group(3)))
    frame["raw_file"] = frame.raw_stem + ".raw"
    actual = frame.groupby("dataset").size().to_dict()
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Common Valid Cohort counts changed: {actual} != {EXPECTED_COUNTS}")
    if not frame.dataset.isin(EXPECTED_COUNTS).all():
        raise ValueError("out-of-scope dataset present")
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
