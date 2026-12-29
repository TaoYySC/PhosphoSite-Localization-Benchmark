"""Redraw Figure 1 and Supplementary Figure 1 panels from strict-accuracy tables."""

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

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from pipelines.figures.nm_canvas import (
    add_axes_mm, annotate, colorbar, dataset_title, export_panel, heatmap_text,
    legend, panel_figure, set_category_ticks, style_axes,
)
from pipelines.figures.nm_config import (
    BOTTOM_MM, DATASET_COLORS, DATASETS, LEFT_MM, LONG_Y_MM, METHOD_COLORS,
    METHODS_NATIVE, RIGHT_MM, ROOT, ROTATED_X_MM, TOP_MM,
)

SRC = ROOT / "results/unified_strict_accuracy/figure1/summaries"
CHAR = ROOT / "results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/dataset_characteristics_distributions.csv"


def accuracy_table():
    summary = pd.read_csv(SRC / "localization_accuracy_by_dataset.csv")
    accuracy = (summary.pivot(index="method", columns="dataset", values="common_accuracy")
                .reindex(index=METHODS_NATIVE, columns=list(DATASETS)) * 100)
    order = accuracy.mean(axis=1, skipna=False).sort_values(ascending=False, kind="stable").index
    return accuracy.loc[order]


def grouped_bars(ax, methods, values_by_dataset, ylim, yticks, ylabel):
    positions = np.arange(len(methods))
    width, spacing = 0.32, 0.42
    for index, dataset in enumerate(DATASETS):
        offset = (index - 0.5) * spacing
        ax.bar(positions + offset, values_by_dataset[dataset], width=width,
               color=DATASET_COLORS[dataset], label=dataset, zorder=2)
    ax.set_xlim(-0.55, len(methods) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions, methods, rotation=28, ha="right", rotation_mode="anchor")
    style_axes(ax)
    set_category_ticks(ax, "x")


def figure1b():
    accuracy = accuracy_table()
    fig, width, height = panel_figure("Figure1B")
    left, bottom = LEFT_MM, ROTATED_X_MM
    ax = add_axes_mm(fig, left, bottom, width - left - RIGHT_MM, height - bottom - 10.0)
    grouped_bars(
        ax, list(accuracy.index),
        {dataset: accuracy[dataset].to_numpy() for dataset in DATASETS},
        (0, 104), np.arange(0, 101, 20), "Localization accuracy (%)",
    )
    for i, method in enumerate(accuracy.index):
        values = [float(accuracy.loc[method, dataset]) for dataset in DATASETS]
        close = abs(values[0] - values[1]) < 1.0
        label_y = [max(values) + 1.8, max(values) + 1.8] if close else [value + 1.6 for value in values]
        for index, value in enumerate(values):
            offset = (index - 0.5) * 0.42
            ha = "center"
            if close:
                ha = "right" if index == 0 else "left"
                offset += -0.04 if index == 0 else 0.04
            annotate(ax, i + offset, label_y[index], f"{value:.1f}", va="bottom", ha=ha)
    legend(fig, *ax.get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(0.5, 0.985), ncol=2)
    export_panel(fig, "Figure1B")
    return accuracy


def figure1c():
    curves = pd.read_csv(SRC / "flr_retention_curve_data.csv")
    fig, width, height = panel_figure("Figure1C")
    legend_w = 32.0
    gap = 4.0
    plot_w = (width - LEFT_MM - legend_w - gap - RIGHT_MM) / 2
    bottom, top = BOTTOM_MM, 12.0
    plot_h = height - bottom - top
    axes = []
    for index, dataset in enumerate(DATASETS):
        left = LEFT_MM + index * (plot_w + gap)
        ax = add_axes_mm(fig, left, bottom, plot_w, plot_h)
        for method in METHODS_NATIVE:
            part = curves[(curves.dataset == dataset) & (curves.method == method)].sort_values("retained")
            ax.plot(part.empirical_flr * 100, part.retention * 100,
                    color=METHOD_COLORS[method], lw=0.75, label=method)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 100)
        ax.set_xticks(np.arange(0, 11, 2))
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_xlabel("Empirical FLR (%)")
        dataset_title(ax, dataset)
        for x in (1, 5):
            ax.axvline(x, color="#B5B5B5", ls="--", lw=0.5, zorder=0)
        style_axes(ax)
        if index == 1:
            ax.tick_params(axis="y", labelleft=False)
        axes.append(ax)
    axes[0].set_ylabel("Retained full-cohort PSMs (%)")
    fig.text(0.5, 1 - 3.2 / height, "Localization yield across empirical FLR thresholds",
             ha="center", va="top", fontsize=7, fontfamily="Arial")
    handles, labels = axes[0].get_legend_handles_labels()
    legend(fig, handles, labels, loc="center left",
           bbox_to_anchor=((width - legend_w + 1.0) / width, 0.50), ncol=1)
    export_panel(fig, "Figure1C")


def site_metric_panel(stem, panels, ylabel, methods):
    fig, width, height = panel_figure(stem)
    n = len(panels)
    bottom = ROTATED_X_MM if n == 1 or panels[0][3] else BOTTOM_MM
    top = 10.0
    gap = 8.0 if n > 1 and stem == "SuppFigure1C" else 10.0
    if stem == "SuppFigure1C":
        plot_w = (width - LEFT_MM - RIGHT_MM - 4.0) / 2
        plot_h = height - ROTATED_X_MM - top
        axes = []
        for index, (frame, metric, title, _) in enumerate(panels):
            ax = add_axes_mm(fig, LEFT_MM + index * (plot_w + 4.0), ROTATED_X_MM, plot_w, plot_h)
            values = frame.pivot(index="method", columns="dataset", values=metric).reindex(methods)
            grouped_bars(ax, methods, {d: values[d].to_numpy() * 100 for d in DATASETS},
                         (0, 105), np.arange(0, 101, 25), ylabel if index == 0 else "")
            dataset_title(ax, title)
            if index == 1:
                ax.set_ylabel("")
            axes.append(ax)
        legend(fig, *axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.99), ncol=2)
    else:
        plot_h = (height - bottom - top - gap * (n - 1)) / n
        axes = []
        for index, (frame, metric, title, rotate) in enumerate(panels):
            y = bottom + (n - 1 - index) * (plot_h + gap)
            ax = add_axes_mm(fig, LEFT_MM, y, width - LEFT_MM - RIGHT_MM, plot_h)
            values = frame.pivot(index="method", columns="dataset", values=metric).reindex(methods)
            grouped_bars(ax, methods, {d: values[d].to_numpy() * 100 for d in DATASETS},
                         (0, 105), np.arange(0, 101, 25), ylabel if index == n // 2 else "")
            dataset_title(ax, title)
            if index < n - 1:
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_xticklabels([])
            axes.append(ax)
        legend(fig, *axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=2)
    export_panel(fig, stem)


def suppfigure1b():
    methods = list(accuracy_table().index)
    recovery = pd.read_csv(SRC / "site_recovery_by_dataset.csv")
    panels = [
        (recovery, "site_precision", "Site precision", False),
        (recovery, "site_recall", "Site recall", False),
        (recovery, "site_f1", "Site F1", True),
    ]
    site_metric_panel("SuppFigure1B", panels, "Site metric (%)", methods)


def suppfigure1c():
    methods = list(accuracy_table().index)
    controlled = pd.read_csv(SRC / "site_recovery_at_controlled_flr.csv")
    panels = [
        (controlled[controlled.target_site_flr.eq(0.01)], "site_recall", "1% site FLR", True),
        (controlled[controlled.target_site_flr.eq(0.05)], "site_recall", "5% site FLR", True),
    ]
    site_metric_panel("SuppFigure1C", panels, "Site recall (%)", methods)


def support_differences(dataset):
    support = pd.read_csv(SRC / "site_recovery_by_psm_support.csv")
    overall = pd.read_csv(SRC / "site_recovery_by_dataset.csv")
    support = support[support.dataset.eq(dataset)]
    overall = overall[overall.dataset.eq(dataset)]
    merged = support.merge(
        overall[["dataset", "method", "site_recall"]].rename(columns={"site_recall": "overall_site_recall"}),
        on=["dataset", "method"], validate="many_to_one",
    )
    merged["delta_recovery_pp"] = (merged.site_recall - merged.overall_site_recall) * 100
    merged["low_support"] = merged.true_unique_sites < 50
    merged["group"] = merged.psm_support
    return merged


def draw_difference(ax, matrix, available, title):
    values = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-40, vmax=40, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), list(matrix.columns))
    ax.set_yticks(range(len(matrix.index)), list(matrix.index))
    dataset_title(ax, title)
    ax.tick_params(length=0)
    set_category_ticks(ax, "x")
    set_category_ticks(ax, "y")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            exists = ((available.method == matrix.index[i]) & (available.group.astype(str) == str(matrix.columns[j]))).any()
            if np.isfinite(value):
                label = f"{value:+.1f}".replace("-", "−")
                color = "white" if abs(value) > 24 else "black"
            else:
                label = "LS" if exists else "NA"
                color = "black"
            heatmap_text(ax, j, i, label, color=color)
    return image


def characteristics_heatmap(dataset, stem):
    frame = pd.read_csv(SRC / "peptide_characteristics_stratification.csv")
    frame = frame[frame.dataset.eq(dataset)]
    support = support_differences(dataset)
    keys = [
        "peptide_length_bin", "precursor_charge_bin", "candidate_site_bin",
        "candidate_peptidoform_bin", "phosphorylation_residue_bin",
    ]
    titles = [
        "Peptide length · accuracy", "Precursor charge · accuracy",
        "Candidate sites · accuracy", "Candidate peptidoforms · accuracy",
        "Phosphorylated residue · accuracy",
    ]
    orders = [
        ["≤12", "13–18", "≥19"], ["2+", "3+", "≥4+"], ["2", "3–4", "5–6", "≥7"],
        ["2", "3–5", "6–10", "≥11"], ["pS", "pT", "pY"],
    ]
    fig, width, height = panel_figure(stem)
    left = LONG_Y_MM
    right = 4.0
    top = 10.0
    bottom = 18.0
    gap_x, gap_y = 22.0, 10.0
    plot_w = (width - left - right - gap_x) / 2
    plot_h = (height - top - bottom - 2 * gap_y) / 3
    image = None
    axes = []
    for index, (key, title, order) in enumerate(zip(keys, titles, orders)):
        row, col = divmod(index, 2)
        ax = add_axes_mm(
            fig, left + col * (plot_w + gap_x),
            height - top - (row + 1) * plot_h - row * gap_y,
            plot_w, plot_h,
        )
        available = frame[(frame.feature == key) & frame.primary_macro_dataset]
        valid = available[~available.low_support]
        labels = order + [v for v in dict.fromkeys(available.group.astype(str)) if str(v) not in order]
        matrix = (valid.set_index(["method", "group"]).delta_accuracy_pp.unstack()
                  .reindex(index=METHODS_NATIVE, columns=labels))
        image = draw_difference(ax, matrix, available, title)
        if col == 1:
            ax.set_yticklabels([])
        axes.append(ax)
    groups = ["1", "2–3", "4–10", "≥11"]
    valid = support[support.primary_macro_dataset & ~support.low_support]
    matrix = (valid.set_index(["method", "group"]).delta_recovery_pp.unstack()
              .reindex(index=METHODS_NATIVE, columns=groups))
    ax = add_axes_mm(fig, left + plot_w + gap_x, height - top - 3 * plot_h - 2 * gap_y, plot_w, plot_h)
    support_available = support.copy()
    support_available["group"] = support_available["psm_support"]
    image = draw_difference(ax, matrix, support_available, "PSM support per site · site recovery")
    ax.set_yticklabels([])
    ax.set_xlabel("Truth-supported PSM count per site")
    fig.text(0.5, 1 - 3.0 / height, dataset, ha="center", va="top", fontsize=7, fontfamily="Arial")
    colorbar(fig, image, (width * 0.28, 7.0, width * 0.44, 2.2), "Within-dataset difference (pp)",
             ticks=[-40, -30, -20, -10, 0, 10, 20, 30, 40])
    export_panel(fig, stem)


def suppfigure1a():
    rows = pd.read_csv(CHAR)
    ids = "PXD000138 PXD031171 PXD007058 PXD014525 PXD028601 PXD008707 PXD013210 PXD000759".split()
    counts = {dataset: 0 for dataset in ids}
    for row in rows.itertuples(index=False):
        if row.feature == "length" and row.dataset in counts:
            counts[row.dataset] += int(row.psms)
    ids = sorted(ids, key=counts.get, reverse=True)
    n = np.array([counts[dataset] for dataset in ids])

    def samples(feature):
        out = []
        for dataset in ids:
            part = rows[(rows.dataset == dataset) & (rows.feature == feature)]
            out.append(np.repeat(part.value.astype(float).astype(int).to_numpy(), part.psms.astype(int).to_numpy()))
        return out

    fig, width, height = panel_figure("SuppFigure1A")
    left, right, top, bottom = LONG_Y_MM, 4.0, 8.0, 18.0
    gap_x, gap_y = 16.0, 12.0
    plot_w = (width - left - right - gap_x) / 2
    plot_h = (height - top - bottom - gap_y) / 2
    y = np.arange(len(ids))
    axes = [
        add_axes_mm(fig, left, height - top - plot_h, plot_w, plot_h),
        add_axes_mm(fig, left + plot_w + gap_x, height - top - plot_h, plot_w, plot_h),
        add_axes_mm(fig, left, bottom, plot_w, plot_h),
        add_axes_mm(fig, left + plot_w + gap_x, bottom, plot_w, plot_h),
    ]
    a, b, c, e = axes
    a.barh(y, n, color="#3D7EA6")
    a.set(xlim=(0, max(n) * 1.3), xlabel="Input PSMs")
    dataset_title(a, "PSM count")
    a.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    for i, value in enumerate(n):
        annotate(a, value + max(n) * 0.025, i, f"{int(value):,}", ha="left")
    boxes = b.boxplot(samples("length"), positions=y, vert=False, showfliers=False,
                      manage_ticks=False, widths=0.5, patch_artist=True,
                      medianprops={"color": "#29323A", "linewidth": 0.75},
                      whiskerprops={"linewidth": 0.5}, capprops={"linewidth": 0.5},
                      boxprops={"linewidth": 0.5})
    for box in boxes["boxes"]:
        box.set_facecolor("white")
        box.set_edgecolor("#29323A")
    b.set(xlabel="Residues", xlim=(4.8, 31.2))
    dataset_title(b, "Peptide length")
    tab10 = __import__("matplotlib").pyplot.get_cmap("tab10")
    composition_colors = [tab10(index) for index in range(4)]
    for ax, feature, bins, labels, title in (
        (c, "charge", [3, 4], ["2+", "3+", "≥4+"], "Precursor charge"),
        (e, "candidate_site_count", [3, 5, 7], ["2", "3–4", "5–6", "≥7"], "Candidate STY sites"),
    ):
        groups = np.array([np.histogram(values, [2, *bins, np.inf])[0] for values in samples(feature)])
        lefts = np.zeros(len(ids))
        for index, label in enumerate(labels):
            widths = 100 * groups[:, index] / n
            ax.barh(y, widths, left=lefts, label=label, color=composition_colors[index])
            lefts += widths
        ax.set(xlim=(0, 100), xlabel="Input PSMs (%)")
        dataset_title(ax, title)
        legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=len(labels))
    for ax in axes:
        ax.set_yticks(y, ids)
        ax.set_ylim(len(ids) - 0.1, -0.9)
        style_axes(ax)
        set_category_ticks(ax, "y")
    export_panel(fig, "SuppFigure1A")


def main():
    figure1b()
    figure1c()
    suppfigure1a()
    suppfigure1b()
    suppfigure1c()
    characteristics_heatmap("PXD000138", "SuppFigure1D")
    characteristics_heatmap("PXD031171", "SuppFigure1E")
    print("figure1 done")


if __name__ == "__main__":
    main()
