"""Peptide-family paired statistics used by the manuscript comparisons."""
from __future__ import annotations

import itertools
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

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = DATA
OUT = ROOT / "results/manuscript_statistics"
K = "psm_id"
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261224
RANDOMIZATION_B = 2000
RANDOMIZATION_SEED = 20261225
EXACT_MAX_FAMILIES = 16
MACRO_BOOTSTRAP_B = 5000
MACRO_BOOTSTRAP_SEED = 20261214


def write_tsv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False, na_rep="NA")
    print("wrote", path, len(frame), flush=True)


def paired_metrics(original: pd.Series, enhanced: pd.Series, families: pd.Series) -> dict:
    original = original.astype(bool)
    enhanced = enhanced.astype(bool)
    n = int(len(original))
    rescue = int((~original & enhanced).sum())
    damage = int((original & ~enhanced).sum())
    net = rescue - damage
    return {
        "paired_n": n,
        "n_families": int(families.nunique()),
        "original_correct": int(original.sum()),
        "enhanced_correct": int(enhanced.sum()),
        "original_accuracy": float(original.mean()) if n else np.nan,
        "enhanced_accuracy": float(enhanced.mean()) if n else np.nan,
        "delta_pp": 100.0 * net / n if n else np.nan,
        "wrong_to_correct": rescue,
        "correct_to_wrong": damage,
        "correct_to_correct": int((original & enhanced).sum()),
        "wrong_to_wrong": int((~original & ~enhanced).sum()),
        "net_correct_gain": net,
    }


def family_parts(original, enhanced, families):
    frame = pd.DataFrame({
        "delta": enhanced.astype(int).to_numpy() - original.astype(int).to_numpy(),
        "family": families.astype(str).to_numpy(),
    })
    grouped = frame.groupby("family", sort=True).delta.agg(["sum", "size"])
    return grouped["sum"].to_numpy(float), grouped["size"].to_numpy(float)


def cluster_bootstrap(original, enhanced, families, replicates=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    sums, sizes = family_parts(original, enhanced, families)
    n = len(sums)
    if n < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(replicates, n))
    draws = 100.0 * sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def family_randomization(original, enhanced, families, replicates=RANDOMIZATION_B, seed=RANDOMIZATION_SEED):
    sums, _ = family_parts(original, enhanced, families)
    observed = float(sums.sum())
    n = len(sums)
    if n == 0:
        return np.nan, "not_evaluable"
    if n <= EXACT_MAX_FAMILIES:
        exceed = 0
        total = 0
        for signs in itertools.product([-1.0, 1.0], repeat=n):
            total += 1
            if abs(float(np.dot(sums, signs))) >= abs(observed) - 1e-12:
                exceed += 1
        return exceed / total, "exact"
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(replicates, n))
    exceed = int((np.abs(signs @ sums) >= abs(observed) - 1e-12).sum())
    return (exceed + 1) / (replicates + 1), "monte_carlo"


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    values = pvalues.to_numpy(float)
    finite = np.isfinite(values)
    adjusted = np.full(len(values), np.nan)
    if finite.any():
        adjusted[finite] = multipletests(values[finite], method="fdr_bh")[1]
    return pd.Series(adjusted, index=pvalues.index)


def stats_row(original, enhanced, families, original_unique=None, enhanced_unique=None) -> dict:
    metrics = paired_metrics(original, enhanced, families)
    n = metrics["paired_n"]
    tied_original = np.nan if original_unique is None else int((~original_unique.astype(bool)).sum())
    tied_enhanced = np.nan if enhanced_unique is None else int((~enhanced_unique.astype(bool)).sum())
    if n == 0:
        ci_low = ci_high = p_family = np.nan
        scheme = "not_evaluable"
        status = "Not evaluable"
    else:
        ci_low, ci_high = cluster_bootstrap(original, enhanced, families)
        p_family, scheme = family_randomization(original, enhanced, families)
        status = "Tested"
    return {
        **metrics,
        "tied_or_unresolved_original": tied_original,
        "tied_or_unresolved_enhanced": tied_enhanced,
        "ci_low_pp": ci_low,
        "ci_high_pp": ci_high,
        "family_randomization_p": p_family,
        "randomization_scheme": scheme,
        "status": status,
        "bootstrap_replicates": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "randomization_replicates": RANDOMIZATION_B,
        "randomization_seed": RANDOMIZATION_SEED,
    }


def apply_bh(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["bh_family"] = family
    tested = frame.status.eq("Tested")
    frame["adjusted_family_p"] = np.nan
    if tested.any():
        frame.loc[tested, "adjusted_family_p"] = bh_adjust(frame.loc[tested, "family_randomization_p"]).to_numpy()
    return frame


def equal_dataset_bootstrap(frame: pd.DataFrame) -> tuple[float, float]:
    codes, levels = pd.factorize(frame.family, sort=True)
    if len(levels) < 5:
        return np.nan, np.nan
    datasets, names = pd.factorize(frame.dataset, sort=True)
    sums = np.zeros((len(levels), len(names), 2))
    changes = frame.enhanced.astype(int) - frame.original.astype(int)
    np.add.at(sums[:, :, 0], (codes, datasets), changes)
    np.add.at(sums[:, :, 1], (codes, datasets), 1)
    values = []
    rng = np.random.default_rng(MACRO_BOOTSTRAP_SEED)
    for start in range(0, MACRO_BOOTSTRAP_B, 100):
        weights = rng.multinomial(len(levels), np.full(len(levels), 1 / len(levels)), size=100)
        samples = (weights @ sums.reshape(len(levels), -1)).reshape(-1, len(names), 2)
        samples = samples[(samples[:, :, 1] > 0).all(axis=1)]
        values.extend((samples[:, :, 0] / samples[:, :, 1]).mean(1) * 100)
    if len(values) < int(0.95 * MACRO_BOOTSTRAP_B):
        return np.nan, np.nan
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(lo), float(hi)
