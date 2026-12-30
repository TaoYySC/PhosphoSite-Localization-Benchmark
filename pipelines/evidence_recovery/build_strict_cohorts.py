#!/usr/bin/env python3
"""Rebuild Figure 3 and Figure 4 cohorts from strict Partial/Strong lists.

Figure 3 keeps Partial/Strong PSMs that also have theoretical features and
directional pair records. Figure 4 keeps every Partial/Strong PSM. Peptide
families are connected components within each dataset. Clusters are assigned
to development and held-out partitions by a deterministic hash with a nominal
60:40 allocation. Development clusters receive GroupKFold folds.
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
from phosloc.paths import DATA

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = DATA
OUT = ROOT / "results/unified_strict_accuracy"
FIG2 = OUT / "figure2/plot_data"
KEY = ["dataset", "psm_id"]
PS = ["Partial disagreement", "Strong disagreement"]
FAMILY = {
    "PXD000138": (ROOT / "results/PXD000138/formal/unified_search/benchmark/split_manifest.tsv",
                  "synthetic_family_component"),
    "PXD031171": (ROOT / "results/PXD031171/formal/splits/split_manifest.tsv", "component_id"),
}


def baseline_groups(theory, coverage):
    return np.select(
        [theory.between(1, 3) & coverage.le(.2), theory.between(1, 3) & coverage.gt(.2),
         theory.ge(4) & coverage.le(.2), theory.ge(4) & coverage.gt(.2), theory.eq(0)],
        ["G1", "G2", "G3", "G4", "Zero theory"], default="Undefined")


def partition_of(cluster):
    digest = hashlib.sha256(("peptide-family|" + cluster).encode()).hexdigest()
    return "development" if int(digest[:12], 16) % 10 < 6 else "held_out"


def chemistry_clusters(frame):
    labels = []
    for dataset, group in frame.groupby("dataset", sort=False):
        group = group.reset_index(drop=True)
        parent = list(range(len(group)))

        def root(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for column in ["peptide_sequence", "spectrum_id", "family", "entity_id"]:
            lookup = {}
            for index, value in enumerate(group[column]):
                if pd.isna(value) or str(value) in ("", "nan", "None"):
                    continue
                key = str(value)
                if key in lookup:
                    parent[root(index)] = root(lookup[key])
                else:
                    lookup[key] = index
        labels.append(pd.Series(
            [f"{dataset}|cluster={root(index)}" for index in range(len(group))],
            index=group.psm_id))
    return pd.concat(labels)


def load_families():
    rows = []
    for dataset, (path, column) in FAMILY.items():
        table = pd.read_csv(path, sep="\t", usecols=["psm_id", column]).drop_duplicates("psm_id")
        rows.append(table.rename(columns={column: "family"}).assign(dataset=dataset))
    return pd.concat(rows, ignore_index=True)


def assign_partitions(frame):
    frame = frame.copy()
    frame["cluster"] = chemistry_clusters(frame).reindex(frame.psm_id).to_numpy()
    frame["leakage_cluster"] = frame.cluster
    frame["partition"] = frame.leakage_cluster.map(partition_of)
    frame["fold"] = -1
    development = frame.partition.eq("development")
    if development.any():
        pending = frame.loc[development].sort_values(["leakage_cluster", "psm_id"])
        fold = pd.Series(-1, index=pending.index)
        splits = list(GroupKFold(min(5, pending.leakage_cluster.nunique())).split(
            pending, groups=pending.leakage_cluster.to_numpy()))
        for index, (_, test) in enumerate(splits):
            fold.iloc[test] = index
        frame.loc[fold.index, "fold"] = fold
    frame["fold"] = frame.fold.astype(int)
    assert frame.groupby("leakage_cluster").partition.nunique().eq(1).all()
    assert frame.groupby("leakage_cluster").fold.nunique().eq(1).all()
    return frame


def build_figure3(geometry, selected):
    s3 = pd.read_csv(
        ROOT / "results/shared_failure_analysis/03_theoretical_features/theoretical_psm_features.tsv",
        sep="\t", usecols=KEY)
    d3 = pd.read_parquet(
        ROOT / "results/pairwise_diagnostic_information_v1/figure2_def/D3_directional_pairs.parquet",
        columns=KEY).drop_duplicates()
    partial = geometry.loc[geometry.disagreement_class.isin(PS), KEY]
    eligible = partial.merge(s3, on=KEY, validate="1:1").merge(d3, on=KEY, validate="1:1")
    chosen = selected.merge(eligible, on=KEY, validate="1:1")
    cohort = chosen[KEY + ["pair_id", "candidate_sites", "truth_sites", "theoretical_sdi_count",
                           "observed_sdi_count", "sdi_coverage", "candidate_count", "peptide_sequence"]].copy()
    cohort["true_position"] = cohort.truth_sites.astype(str)
    cohort["group"] = baseline_groups(cohort.theoretical_sdi_count, cohort.sdi_coverage)
    spectra = pd.read_parquet(
        ROOT / "results/unified_strict_accuracy/figure1/plot_data/input_psms.parquet",
        columns=KEY + ["spectrum_id"]).drop_duplicates(KEY)
    cohort = cohort.merge(spectra, on=KEY, validate="1:1")
    cohort = cohort.drop(columns="truth_sites").sort_values(KEY, kind="stable").reset_index(drop=True)
    assert cohort.psm_id.is_unique
    out = OUT / "figure3/inputs"
    out.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(out / "cohort.parquet", index=False)
    summary = {"analysis": "Figure 3 strict Partial/Strong expansion cohort"}
    (out / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
    print("figure3 cohort written", flush=True)
    return cohort


def build_figure4(geometry, selected):
    partial = geometry.loc[geometry.disagreement_class.isin(PS), KEY]
    evaluation = pd.read_parquet(
        ROOT / "results/unified_strict_accuracy/figure1/plot_data/input_psms.parquet",
        columns=KEY + ["spectrum_id", "peptide_sequence", "entity_id", "synthetic_family_component",
                       "candidate_sites", "truth_sites", "charge", "other_modifications",
                       "raw_file", "native_scan", "candidate_count"]).drop_duplicates(KEY)
    families = load_families()
    cohort = partial.merge(selected[KEY + ["peptide_sequence", "candidate_sites", "truth_sites",
                                           "theoretical_sdi_count", "sdi_coverage", "candidate_count",
                                           "charge", "other_modifications", "raw_file", "native_scan"]],
                           on=KEY, validate="1:1")
    cohort = cohort.merge(evaluation[KEY + ["spectrum_id", "entity_id", "synthetic_family_component"]],
                          on=KEY, validate="1:1")
    cohort = cohort.merge(families, on=KEY, how="left")
    cohort.loc[cohort.dataset.eq("PXD031171"), "family"] = cohort.loc[
        cohort.dataset.eq("PXD031171"), "synthetic_family_component"]
    cohort["group"] = baseline_groups(cohort.theoretical_sdi_count, cohort.sdi_coverage)
    cohort["true_position"] = cohort.truth_sites.astype(str)
    cohort["n_candidates"] = cohort.candidate_count
    cohort = assign_partitions(cohort)
    columns = KEY + ["peptide_sequence", "spectrum_id", "candidate_sites", "true_position", "group",
                     "leakage_cluster", "partition", "fold", "cluster", "charge",
                     "other_modifications", "raw_file", "native_scan", "n_candidates"]
    manifest = cohort[columns].copy()
    assert manifest.psm_id.is_unique
    out = OUT / "figure4/inputs"
    out.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out / "cohort.parquet", index=False)
    manifest.to_parquet(out / "feature_psms.parquet", index=False)
    held = manifest.partition.eq("held_out") & manifest.group.isin(["G2", "G3"])
    summary = {
        "analysis": "Figure 4 strict Partial/Strong reranking cohort",
        "heldout_g2_g3": {
            f"{dataset}|{group}": int(count)
            for (dataset, group), count in manifest.loc[held].groupby(["dataset", "group"]).size().items()
        },
    }
    (out / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
    print("figure4 cohort written", flush=True)


def main():
    geometry = pd.read_parquet(FIG2 / "psm_geometry.parquet", columns=KEY + ["disagreement_class"])
    selected = pd.read_parquet(FIG2 / "selected_minimum_count_pairs.parquet")
    build_figure3(geometry, selected)
    build_figure4(geometry, selected)


if __name__ == "__main__":
    main()
