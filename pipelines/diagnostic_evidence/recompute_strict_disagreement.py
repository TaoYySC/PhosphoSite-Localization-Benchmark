#!/usr/bin/env python3
"""Rebuild Figure 2 disagreement classes from strict unique-top calls.

A method votes for a site only when it returns one top candidate. Tied calls
contribute no site vote. Class thresholds stay 10 / 8-9 / 6-7 / <=5.
"""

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

from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = DATA
sys.path.insert(0, str(CODE / "pipelines/diagnostic_evidence"))
import pipelines.diagnostic_evidence.disagreement_with_prosit_ptm as f2  # noqa: E402

EVAL = ROOT / "results/unified_strict_accuracy/figure1/plot_data/psm_evaluation_strict.parquet"
NEW = ROOT / "results/unified_strict_accuracy/figure2"
TARGET = ROOT / "Figure1_Individual_Plots/unified_strict_accuracy"
PLOTS = NEW / "individual_plots"
GEOMETRY = NEW / "plot_data"


def classify10(votes):
    return np.select([votes.eq(10), votes.ge(8), votes.ge(6)], f2.CL[:3], default=f2.CL[3])


def build_votes(q):
    ev = pd.read_parquet(
        EVAL,
        columns=f2.KEY + ["method", "predicted_sites", "is_correct", "tie_count",
                          "common_evaluable", "method_evaluable", "prediction_state", "truth_sites"],
    )
    valid = ev[ev.common_evaluable & ev.method_evaluable].copy()
    unique = valid.tie_count.eq(1) & valid.predicted_sites.astype(str).ne("")
    pred = valid.loc[unique].pivot(index=f2.KEY, columns="method", values="predicted_sites")
    pred = pred.reindex(columns=f2.METHODS10)
    correct = valid.pivot(index=f2.KEY, columns="method", values="is_correct")[f2.METHODS10].astype(float)
    f2.check("ten calls exist for every common PSM", correct.notna().all().all() and len(correct) == len(q) and len(q) > 0)

    def max_unique_votes(row):
        answers = [value for value in row.tolist() if pd.notna(value) and str(value) != ""]
        return max(Counter(answers).values()) if answers else 0

    votes = pd.DataFrame({
        "votes10": pred.apply(max_unique_votes, axis=1),
        "fraction10": correct.mean(axis=1),
    })
    merged = q[f2.KEY].merge(votes.reset_index(), on=f2.KEY, validate="1:1")
    merged["new_class"] = classify10(merged.votes10)
    return ev, valid, merged


def write_tables(q, h, valid, votes):
    def table(name, frame):
        frame.to_csv(NEW / "tables" / name, index=False, na_rep="NA")

    counts = q.groupby(["dataset", "disagreement_class"]).size().rename("psms").reset_index()
    counts["common_psms"] = counts.dataset.map(q.groupby("dataset").size())
    counts["fraction"] = counts.psms / counts.common_psms
    table("localization_disagreement_by_dataset.csv", counts)
    f2.check("class counts cover the cohort", counts.groupby("dataset").psms.sum().eq(q.groupby("dataset").size()).all())

    cls = votes[f2.KEY + ["new_class"]].rename(columns={"new_class": "disagreement_class"})
    acc = valid.merge(cls, on=f2.KEY, validate="many_to_one")
    acc = acc.groupby(["dataset", "method", "disagreement_class"]).agg(
        psms=("psm_id", "size"), correct=("is_correct", "sum")).reset_index()
    acc["accuracy"] = acc.correct / acc.psms
    table("accuracy_across_disagreement_levels.csv", acc)

    bins = ["0", "1–2", "3–4", "≥5"]
    q = q.copy()
    q["minimum_sdi_bin"] = pd.cut(q.minimum_pairwise_sdi_count, [-1, 0, 2, 4, np.inf], labels=bins)
    d3 = q.groupby(["dataset", "disagreement_class", "minimum_sdi_bin"], observed=False).size().rename("psms").reset_index()
    d3["group_total"] = d3.groupby(["dataset", "disagreement_class"]).psms.transform("sum")
    d3["percent"] = d3.psms / d3.group_total * 100
    table("D3_minimum_pairwise_sdi_distribution.csv", d3)

    e2 = h.groupby(["dataset", "disagreement_class"]).agg(
        psms=("psm_id", "size"), theoretical=("theoretical_sdi_count", "sum"),
        detected=("observed_sdi_count", "sum")).reset_index()
    e2["undetected"] = e2.theoretical - e2.detected
    e2["detected_fraction"] = e2.detected / e2.theoretical
    table("E2_detected_undetected_sdi.csv", e2)

    distance = q[f2.KEY + ["nearest_candidate_distance"]].merge(
        votes[f2.KEY + ["new_class"]].rename(columns={"new_class": "disagreement_class"}),
        on=f2.KEY, validate="1:1")
    f2.check("candidate distance covers the cohort", len(distance) == len(q) and len(q) > 0)
    table("D1_candidate_distance_psm.csv", distance)
    return acc


def figure2f(h_new):
    import importlib.util
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = importlib.util.spec_from_file_location(
        "stratification_build", Path(__file__).resolve().parents[1] / "evidence_recovery/archived/stratification_build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    table = f2.composition_table(h_new, h_new.disagreement_class.to_numpy())
    table.to_csv(NEW / "tables/F_baseline_group_composition.csv", index=False)
    build.OUT = PLOTS
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "font.weight": "normal",
                         "axes.titleweight": "normal", "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.linewidth": .6, "figure.facecolor": "white",
                         "savefig.facecolor": "white"})
    build.plot_composition(table)
    plt.rcdefaults()


def main() -> None:
    f2.NEW = NEW
    f2.EVAL = EVAL
    f2.TARGET = TARGET
    f2.PLOTS = PLOTS
    f2.CHECKS = []
    for folder in ["plot_data", "tables", "individual_plots", "configs", "audits"]:
        (NEW / folder).mkdir(parents=True, exist_ok=True)

    frames = {}
    for name in ["psm_sdi_metrics", "selected_minimum_count_pairs", "psm_geometry"]:
        path = GEOMETRY / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        frames[name] = pd.read_parquet(path)
    evaluable = pd.read_parquet(EVAL, columns=f2.KEY + ["method", "common_evaluable", "method_evaluable"])
    counts = evaluable.loc[evaluable.common_evaluable & evaluable.method_evaluable].groupby(f2.KEY).method.nunique()
    keys = counts[counts.eq(len(f2.METHODS10))].reset_index()[f2.KEY]
    for name in frames:
        frames[name] = frames[name].merge(keys, on=f2.KEY, how="inner")
    ev, valid, votes = build_votes(frames["psm_sdi_metrics"])
    new = f2.relabel(frames, votes)
    acc = write_tables(new["psm_sdi_metrics"], new["selected_minimum_count_pairs"], valid, votes)
    # Figure 2G and SuppFigure 2F use unique-call errors. Unique calls are unchanged
    # by the strict rule, so the existing error definitions remain valid.
    counts, sensitivity = f2.error_tables(ev)
    figure2f(new["selected_minimum_count_pairs"])
    f2.draw_panels(counts, sensitivity, acc)
    f2.copy_outputs()

    summary = votes.groupby(["dataset", "new_class"]).size().rename("psms").reset_index()
    summary.to_csv(NEW / "tables/strict_disagreement_counts.csv", index=False)
    print(summary.to_string(index=False))
    partial = votes.new_class.isin(["Partial disagreement", "Strong disagreement"])
    print("Partial+Strong", votes.loc[partial].groupby("dataset").size().to_dict())
    print("saved", TARGET)


if __name__ == "__main__":
    main()
