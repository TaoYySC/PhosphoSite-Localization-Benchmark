#!/usr/bin/env python3
"""Rebuild Figure 3 and Figure 4 cohorts from the strict Partial/Strong lists.

Figure 3 keeps the existing pairwise-evidence eligibility: Partial/Strong, present in
the theoretical-feature table, and present in the directional pair ledger.
Figure 4 keeps every Partial/Strong PSM. PSMs already in the adopted Figure 4 cohort
keep their frozen leakage cluster, partition and fold. Newly entering PSMs join an
existing leakage cluster when their sequence or chemistry cluster is already present;
otherwise they form a new cluster and receive the original hash partition.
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

from pathlib import Path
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
    digest = hashlib.sha256(("Figure3B-20261210|" + cluster).encode()).hexdigest()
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
    summary = {
        "psms": int(len(cohort)),
        "by_dataset": cohort.groupby("dataset").size().astype(int).to_dict(),
        "by_group": {f"{dataset}|{group}": int(count)
                     for (dataset, group), count in cohort.groupby(["dataset", "group"]).size().items()},
    }
    (out / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
    print("figure3", json.dumps(summary), flush=True)
    return cohort


def build_figure4(geometry, selected):
    frozen = pd.read_parquet(ROOT / "Figure4_Prosit_Workspace/inputs/cohort.parquet")
    partial = geometry.loc[geometry.disagreement_class.isin(PS), KEY]
    assert set(map(tuple, frozen[KEY].to_numpy())) <= set(map(tuple, partial.to_numpy()))
    entered = partial.merge(frozen[KEY], on=KEY, how="left", indicator=True)
    entered = entered.loc[entered._merge.eq("left_only"), KEY]
    evaluation = pd.read_parquet(
        ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2_with_prosit_ptm/plot_data/psm_evaluation_with_prosit_ptm.parquet",
        columns=KEY + ["spectrum_id", "common_evaluable"]).drop_duplicates(KEY)
    cohort_meta = pd.read_parquet(
        ROOT / "results/relocalization_v2/e13_orthogonal_matrix/Figure3_Orthogonal_TenDataset/v20261204_171513/cohorts/cohort.parquet",
        columns=["dataset", "benchmark_psm_id", "entity_id", "synthetic_family_component", "spectrum_id"])
    cohort_meta = cohort_meta.rename(columns={"benchmark_psm_id": "psm_id",
                                              "synthetic_family_component": "family"})
    families = load_families()
    frozen_family = frozen[KEY + ["peptide_sequence", "spectrum_id", "cluster", "leakage_cluster",
                                  "partition", "fold"]].merge(
        cohort_meta[KEY + ["family", "entity_id"]], on=KEY, how="left", validate="1:1")
    added = entered.merge(selected[KEY + ["peptide_sequence", "candidate_sites", "truth_sites",
                                          "theoretical_sdi_count", "sdi_coverage", "candidate_count",
                                          "charge", "other_modifications", "raw_file", "native_scan"]],
                          on=KEY, validate="1:1")
    added = added.merge(evaluation, on=KEY, validate="1:1")
    assert added.common_evaluable.all()
    added = added.merge(families, on=KEY, how="left")
    added.loc[added.dataset.eq("PXD031171"), "family"] = pd.NA
    added["entity_id"] = pd.NA
    added["group"] = baseline_groups(added.theoretical_sdi_count, added.sdi_coverage)
    added["true_position"] = added.truth_sites.astype(str)
    added["n_candidates"] = added.candidate_count

    universe = pd.concat([
        frozen_family[KEY + ["peptide_sequence", "spectrum_id", "family", "entity_id"]],
        added[KEY + ["peptide_sequence", "spectrum_id", "family", "entity_id"]],
    ], ignore_index=True)
    assert universe.psm_id.is_unique
    expanded = chemistry_clusters(universe)
    added = added.merge(expanded.rename("expanded_cluster"), left_on="psm_id", right_index=True)
    frozen_expanded = frozen_family[["psm_id", "cluster", "leakage_cluster", "partition", "fold"]].merge(
        expanded.rename("expanded_cluster"), left_on="psm_id", right_index=True, validate="1:1")

    component_leakage = {}
    conflicts = []
    for component, group in frozen_expanded.groupby("expanded_cluster"):
        labels = set(group.leakage_cluster)
        if len(labels) != 1:
            conflicts.append((component, sorted(labels)))
        component_leakage[component] = sorted(labels)[0]
    print("expanded components merging frozen leakage clusters", len(conflicts), flush=True)
    assert not conflicts

    known_sequences = set(frozen.peptide_sequence)
    sequence_leakage = frozen.drop_duplicates("peptide_sequence").set_index("peptide_sequence").leakage_cluster
    # A sequence can sit in only one frozen leakage cluster.
    assert frozen.groupby("peptide_sequence").leakage_cluster.nunique().le(1).all()

    rows = []
    new_cluster_members = {}
    for row in added.itertuples(index=False):
        component = row.expanded_cluster
        if component in component_leakage:
            leakage = component_leakage[component]
            source = "existing_chemistry"
        elif row.peptide_sequence in known_sequences:
            leakage = sequence_leakage.loc[row.peptide_sequence]
            source = "existing_sequence"
        else:
            leakage = None
            source = "new"
        rows.append(dict(
            dataset=row.dataset, psm_id=row.psm_id, peptide_sequence=row.peptide_sequence,
            spectrum_id=row.spectrum_id, candidate_sites=row.candidate_sites,
            true_position=row.true_position, group=row.group, charge=row.charge,
            other_modifications=row.other_modifications, raw_file=row.raw_file,
            native_scan=int(row.native_scan), theoretical_sdi_count=row.theoretical_sdi_count,
            sdi_coverage=row.sdi_coverage, n_candidates=int(row.n_candidates),
            family=row.family, expanded_cluster=component, leakage_cluster=leakage,
            assignment=source))
        if leakage is None:
            new_cluster_members.setdefault(component, []).append(row.peptide_sequence)
    added = pd.DataFrame(rows)
    for component, sequences in new_cluster_members.items():
        label = min("sequence:" + sequence for sequence in sequences)
        added.loc[added.expanded_cluster.eq(component) & added.leakage_cluster.isna(), "leakage_cluster"] = label
    new_labels = added.loc[added.assignment.eq("new"), "leakage_cluster"]
    assert new_labels.notna().all() and new_labels.str.startswith("sequence:").all()
    assert not set(new_labels) & set(frozen.leakage_cluster)

    frozen_lookup = frozen.drop_duplicates("leakage_cluster").set_index("leakage_cluster")
    added["partition"] = added.leakage_cluster.map(
        lambda cluster: frozen_lookup.partition.get(cluster, partition_of(cluster)))
    added["fold"] = added.leakage_cluster.map(lambda cluster: frozen_lookup.fold.get(cluster, np.nan))
    pending = added.partition.eq("development") & added.fold.isna()
    if pending.any():
        rows_pending = added[pending].sort_values(["leakage_cluster", "psm_id"])
        fold = pd.Series(-1, index=rows_pending.index)
        splits = list(GroupKFold(min(5, rows_pending.leakage_cluster.nunique())).split(
            rows_pending, groups=rows_pending.leakage_cluster.to_numpy()))
        for index, (_, test) in enumerate(splits):
            fold.iloc[test] = index
        added.loc[fold.index, "fold"] = fold
    added.loc[added.partition.eq("held_out"), "fold"] = -1
    assert added.fold.notna().all()
    added["fold"] = added.fold.astype(int)
    assert added.groupby("leakage_cluster").partition.nunique().eq(1).all()
    assert added.groupby("leakage_cluster").fold.nunique().eq(1).all()

    archived = frozen[KEY + ["peptide_sequence", "spectrum_id", "candidate_sites", "true_position",
                             "group", "leakage_cluster", "partition", "fold", "cluster"]].copy()
    archived["cohort"] = "retained"
    added_out = added.assign(cohort="added", cluster=added.expanded_cluster)
    columns = KEY + ["peptide_sequence", "spectrum_id", "candidate_sites", "true_position", "group",
                     "leakage_cluster", "partition", "fold", "cluster", "cohort"]
    manifest = pd.concat([archived[columns], added_out[columns]], ignore_index=True)
    assert manifest.psm_id.is_unique and len(manifest) == len(partial)
    assert manifest.groupby(["dataset", "leakage_cluster"]).partition.nunique().eq(1).all()
    # A retained leakage cluster must keep one fold after the expansion.
    joined = manifest.merge(frozen[KEY + ["fold", "partition"]], on=KEY, suffixes=("", "_frozen"))
    assert joined.fold.eq(joined.fold_frozen).all() and joined.partition.eq(joined.partition_frozen).all()

    out = OUT / "figure4/inputs"
    out.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out / "cohort.parquet", index=False)
    added.to_parquet(out / "added_psms.parquet", index=False)
    summary = {
        "retained": int((manifest.cohort == "retained").sum()),
        "added": int((manifest.cohort == "added").sum()),
        "added_by_assignment": added.assignment.value_counts().to_dict(),
        "added_by_partition": added.partition.value_counts().to_dict(),
        "heldout_g2_g3": {f"{dataset}|{group}": int(count)
                          for (dataset, group), count in
                          manifest.loc[manifest.partition.eq("held_out") & manifest.group.isin(["G2", "G3"])]
                          .groupby(["dataset", "group"]).size().items()},
        "component_conflicts": len(conflicts),
    }
    (out / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
    print("figure4", json.dumps(summary), flush=True)


def main():
    geometry = pd.read_parquet(FIG2 / "psm_geometry.parquet", columns=KEY + ["disagreement_class"])
    selected = pd.read_parquet(FIG2 / "selected_minimum_count_pairs.parquet")
    build_figure3(geometry, selected)
    build_figure4(geometry, selected)


if __name__ == "__main__":
    main()
