#!/usr/bin/env python3
"""Evaluate the native Prosit-22PTM localization output against synthetic-peptide truth.

Truth is joined only after Oktoberfest has finished. As in the paper's synthetic
datasets, the FLR is the observed misassignment rate: PSMs passing 1% PSM FDR are
ranked by localization probability and the FLR at each cut is the fraction of
wrongly localized sites. Reported separately for sites with and without an
adjacent S/T/Y candidate (paper Fig. 4c/d definition).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PHOSPHO = "[UNIMOD:21]"


def phospho_sites(modified: str) -> list[int]:
    seq = str(modified).strip("_.")
    residue = 0
    sites: list[int] = []
    i = 0
    while i < len(seq):
        if seq.startswith(PHOSPHO, i):
            sites.append(residue)
            i += len(PHOSPHO)
        elif seq[i] == "[":
            i = seq.find("]", i) + 1
        else:
            if seq[i].isalpha() and seq[i].isupper():
                residue += 1
            i += 1
    return sites


def run_key(value: object) -> str:
    name = str(value)
    name = name[: -len(".raw")] if name.endswith(".raw") else name
    return name[len("run_") :] if name.startswith("run_") else name


def flr_curve(frame: pd.DataFrame, threshold: float = 0.01) -> dict:
    """Observed FLR when taking calls in order of decreasing localization probability."""
    ordered = frame.sort_values("loc_prob", ascending=False)
    if ordered.empty:
        return {"n": 0, "n_at_flr": 0, "correct_at_flr": 0, "loc_prob_cutoff": None}
    wrong = (~ordered["truth_match"]).cumsum().to_numpy()
    flr = wrong / np.arange(1, len(ordered) + 1)
    ok = np.flatnonzero(flr <= threshold)
    n = int(ok[-1] + 1) if len(ok) else 0
    return {
        "n": int(len(ordered)),
        "n_at_flr": n,
        "correct_at_flr": int(n - wrong[n - 1]) if n else 0,
        "loc_prob_cutoff": float(ordered["loc_prob"].iloc[n - 1]) if n else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-psm", required=True, help="dl_benchmark_v1/benchmark_psm.tsv")
    parser.add_argument("--localized-psms", required=True, help="rescore.percolator_with_prob.psms.txt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fdr", type=float, default=0.01)
    parser.add_argument("--flr", type=float, default=0.01)
    args = parser.parse_args()

    bench = pd.read_csv(args.benchmark_psm, sep="\t", dtype=str, keep_default_na=False)
    loc = pd.read_csv(args.localized_psms, sep="\t", dtype={"filename": str}, keep_default_na=False)
    loc["run_key"] = loc["filename"].map(run_key)
    loc["scan"] = loc["PSMId"].str.extract(r"^run_[^-]+-(\d+)-", expand=False).astype(int)
    loc = loc[~loc["PSMId"].str.contains("decoy", case=False)]
    loc["pred_site"] = loc["peptide"].map(lambda s: (phospho_sites(s) or [np.nan])[0] if len(phospho_sites(s)) == 1 else np.nan)
    for col in ("loc_prob", "loc_prob_delta", "q-value"):
        loc[col] = pd.to_numeric(loc[col], errors="coerce")

    # PXD031171 benchmark tables use other column names
    bench = bench.rename(
        columns={"scan_number": "native_scan", "sequence": "peptide_sequence", "ground_truth_site": "truth_sites"}
    ).loc[:, lambda frame: ~frame.columns.duplicated()]
    bench["run_key"] = bench["raw_file"].map(run_key)
    runs = set(loc["run_key"])
    bench = bench[bench["run_key"].isin(runs)].copy()
    bench["scan"] = bench["native_scan"].astype(int)
    if loc.duplicated(["run_key", "scan"]).any():
        raise ValueError("duplicate run/scan rows in localized output")

    cols = ["run_key", "scan", "pred_site", "loc_prob", "loc_prob_delta", "q-value"]
    scored = bench.merge(loc[cols], on=["run_key", "scan"], how="left", validate="one_to_one")
    scored["localized"] = scored["pred_site"].notna()
    scored["truth_match"] = scored["localized"] & (scored["pred_site"].astype("Int64").astype(str) == scored["truth_sites"])

    def adjacent(row: pd.Series) -> bool:
        site = int(row["truth_sites"])
        seq = row["peptide_sequence"]
        neighbours = [seq[j - 1] for j in (site - 1, site + 1) if 1 <= j <= len(seq)]
        return any(a in "STY" for a in neighbours)

    scored["adjacent"] = scored.apply(adjacent, axis=1)
    scored["passes_psm_fdr"] = scored["q-value"].le(args.fdr)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out / "fixed_cohort_localization.tsv", sep="\t", index=False)

    def summary(frame: pd.DataFrame) -> dict:
        passing = frame[frame["localized"] & frame["passes_psm_fdr"]]
        return {
            "cohort_psms": int(len(frame)),
            "localized": int(frame["localized"].sum()),
            "top1_over_cohort": float(frame["truth_match"].mean()) if len(frame) else None,
            "top1_over_localized": float(frame.loc[frame["localized"], "truth_match"].mean()) if frame["localized"].any() else None,
            "pass_psm_fdr": int(len(passing)),
            "top1_over_psm_fdr_pass": float(passing["truth_match"].mean()) if len(passing) else None,
            "flr_curve_on_psm_fdr_pass": flr_curve(passing, args.flr),
        }

    metrics = {
        "method": "Prosit-22PTM + Oktoberfest paper snapshot (3e0ddcc) native localization",
        "fdr_threshold": args.fdr,
        "flr_threshold": args.flr,
        "runs": sorted(runs),
        "all": summary(scored),
        "adjacent": summary(scored[scored["adjacent"]]),
        "non_adjacent": summary(scored[~scored["adjacent"]]),
        "truth_used_only_after_oktoberfest_completed": True,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="ascii")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
