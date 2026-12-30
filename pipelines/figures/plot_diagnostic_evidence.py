"""Redraw Figure 2 and Supplementary Figure 2 panels from frozen strict tables."""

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

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from pipelines.figures.nm_canvas import (
    add_axes_mm, annotate, dataset_title, export_panel, heatmap_text, legend,
    panel_figure, set_category_ticks, style_axes,
)
from pipelines.figures.nm_config import (
    BOTTOM_MM, CLASS_COLORS, CLASS_ORDER, CLASS_SHORT, DATASET_COLORS, DATASETS,
    LEFT_MM, LONG_Y_MM, METHODS_NATIVE, RIGHT_MM, ROOT, ROTATED_X_MM, TOP_MM,
    display_category,
)

F2 = ROOT / "results/unified_strict_accuracy/figure2"
PAIR = ROOT / "results/pairwise_diagnostic_information_v1/figure2_ef"
SDI_SUMMARY = ROOT / "results/manuscript_figures/main/Figure3_Mechanistic_Rescue/quadrant_analysis/tables/sdi_cut_distribution_summary.csv"
GROUP_COLORS = {"G1": "#CFD4DB", "G2": "#6CB5AA", "G3": "#E5A667", "G4": "#8BABD1"}


def box_metric(stem, source, metric, ylabel, show_counts=False):
    frame = pd.read_parquet(source, columns=["dataset", "disagreement_class", metric])
    groups = frame.groupby(["dataset", "disagreement_class"])[metric]
    fig, width, height = panel_figure(stem)
    left_mm = 16.0
    ax = add_axes_mm(fig, left_mm, BOTTOM_MM, width - left_mm - RIGHT_MM, height - BOTTOM_MM - 10.0)
    positions = np.arange(len(CLASS_ORDER))
    for index, dataset in enumerate(DATASETS):
        values = [groups.get_group((dataset, level)).dropna().to_numpy() for level in CLASS_ORDER]
        spacing = 0.36 if show_counts else 0.29
        boxes = ax.boxplot(
            values, positions=positions + (index - 0.5) * spacing,
            widths=0.28 if show_counts else 0.24, whis=1.5, showfliers=False,
            patch_artist=True, manage_ticks=False,
            medianprops={"color": "#17202A", "linewidth": 0.75},
            whiskerprops={"linewidth": 0.5}, capprops={"linewidth": 0.5},
            boxprops={"linewidth": 0.5},
        )
        for box in boxes["boxes"]:
            box.set_facecolor(DATASET_COLORS[dataset])
            box.set_edgecolor("black")
    ax.set_xlim(-0.62, 3.62)
    ax.set_ylim(0, 1.03 if show_counts else 1)
    ax.set_yticks(np.linspace(0, 1, 6 if show_counts else 5))
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions, CLASS_SHORT)
    style_axes(ax)
    set_category_ticks(ax, "x")
    legend(fig, handles=[Patch(facecolor=DATASET_COLORS[d], edgecolor="black", label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2)
    export_panel(fig, stem)


def figure2a():
    counts = pd.read_csv(F2 / "tables/localization_disagreement_by_dataset.csv")
    percentages = (counts.pivot(index="dataset", columns="disagreement_class", values="fraction")
                   .loc[list(DATASETS), list(CLASS_COLORS)] * 100)
    fig, width, height = panel_figure("Figure2A")
    ax = add_axes_mm(fig, LEFT_MM, 28.0, width - LEFT_MM - RIGHT_MM, height - 28.0 - TOP_MM)
    x = np.arange(len(DATASETS))
    bottom = np.zeros(len(DATASETS))
    for category, color in CLASS_COLORS.items():
        values = percentages[category].to_numpy()
        ax.bar(x, values, 0.62, bottom=bottom, color=color, edgecolor="white", linewidth=0.4, label=category)
        text_color = "white" if category in ("Full consensus", "Strong disagreement") else "#202B33"
        for center, y0, value in zip(x, bottom, values):
            annotate(ax, center, y0 + value / 2, f"{value:.1f}", color=text_color)
        bottom += values
    ax.set(xlim=(-0.55, 1.55), ylim=(0, 100), ylabel="Common evaluable PSMs (%)")
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(x, DATASETS)
    ax.tick_params(axis="x", length=0, pad=3)
    style_axes(ax)
    set_category_ticks(ax, "x")
    legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=1)
    export_panel(fig, "Figure2A")


def figure2d():
    data = pd.read_csv(F2 / "tables/D3_minimum_pairwise_sdi_distribution.csv", dtype={"minimum_sdi_bin": str})
    bins = {"1–2": "#8C6BB1", "3–4": "#A8C4DA", "≥5": "#D7E4EF"}
    fig, width, height = panel_figure("Figure2D")
    ax = add_axes_mm(fig, LEFT_MM, BOTTOM_MM, width - LEFT_MM - RIGHT_MM, height - BOTTOM_MM - 14.0)
    centers = np.arange(len(CLASS_ORDER))
    for index, dataset in enumerate(DATASETS):
        x = centers + (index - 0.5) * 0.35
        subset = data[data.dataset.eq(dataset)]
        counts = subset.pivot(index="disagreement_class", columns="minimum_sdi_bin", values="psms").loc[CLASS_ORDER, ["0", *bins]]
        percentages = counts.div(counts.sum(axis=1), axis=0) * 100
        bottom = np.zeros(len(CLASS_ORDER))
        for label, color in bins.items():
            heights = percentages[label].to_numpy()
            ax.bar(x, heights, width=0.30, bottom=bottom, color=color, edgecolor="white", linewidth=0.35)
            for pos, start, value in zip(x, bottom, heights):
                annotate(ax, pos, start + value / 2, f"{value:.0f}%",
                         color="white" if label == "1–2" else "#202B33")
            bottom += heights
    ax.set(xlim=(-0.53, 3.53), ylim=(0, 100), ylabel="PSMs (%)")
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(centers, CLASS_SHORT)
    style_axes(ax)
    set_category_ticks(ax, "x")
    legend(fig, handles=[Patch(facecolor=c, label=l) for l, c in bins.items()],
           loc="upper center", bbox_to_anchor=(0.55, 0.995), ncol=3, title="Minimum pairwise SDIs")
    fig.text(0.55, 1 - 11.5 / height, f"{DATASETS[0]} (left)     {DATASETS[1]} (right)",
             ha="center", va="top", fontsize=6, fontfamily="Arial")
    export_panel(fig, "Figure2D")


def figure2e():
    counts = pd.read_csv(F2 / "tables/E2_detected_undetected_sdi.csv").set_index(["dataset", "disagreement_class"])
    fig, width, height = panel_figure("Figure2E")
    ax = add_axes_mm(fig, LEFT_MM, BOTTOM_MM, width - LEFT_MM - RIGHT_MM, height - BOTTOM_MM - 14.0)
    centers = np.arange(len(CLASS_ORDER))
    colors = [CLASS_COLORS[c] for c in CLASS_ORDER]
    for index, dataset in enumerate(DATASETS):
        positions = centers + (index - 0.5) * 0.35
        group = counts.loc[dataset].loc[CLASS_ORDER]
        detected = 100 * group.detected / group.theoretical
        ax.bar(positions, detected, width=0.30, color=colors)
        ax.bar(positions, 100 - detected, width=0.30, bottom=detected, color="#D3D3D3")
        for category_index, (position, value) in enumerate(zip(positions, detected)):
            annotate(ax, position, value / 2, f"{value:.1f}%",
                     color="white" if category_index in (0, 3) else "#202B33")
    ax.set(xlim=(-0.53, 3.53), ylim=(0, 100), ylabel="SDI identities (%)")
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(centers, CLASS_SHORT)
    style_axes(ax)
    set_category_ticks(ax, "x")
    detected_key = tuple(Patch(facecolor=color) for color in colors)
    legend(fig, [detected_key, Patch(facecolor="#D3D3D3")], ["Detected", "Undetected"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.08)},
           loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=2, handlelength=2.4)
    fig.text(0.54, 1 - 11.5 / height, f"{DATASETS[0]} (left)     {DATASETS[1]} (right)",
             ha="center", va="top", fontsize=6, fontfamily="Arial")
    export_panel(fig, "Figure2E")


def figure2f():
    composition = pd.read_csv(F2 / "tables/F_baseline_group_composition.csv")
    fig, width, height = panel_figure("Figure2F")
    diagram = add_axes_mm(fig, 16.0, 20.0, 52.0, 46.0)
    diagram.set(xlim=(0, 2), ylim=(0, 2), xlabel="Theoretical SDI count", ylabel="Experimental SDI coverage")
    diagram.set_xticks([0.5, 1.5], ["1–3", "≥4"])
    diagram.set_yticks([0.5, 1.5], ["≤20%", ">20%"])
    diagram.tick_params(length=0)
    for row in range(2):
        for col in range(2):
            group = [["G1", "G3"], ["G2", "G4"]][row][col]
            diagram.add_patch(Rectangle((col, row), 1, 1, facecolor=GROUP_COLORS[group], edgecolor="white", lw=0.5))
            diagram.text(col + 0.5, row + 0.52,
                         f"{group}\n{'Few' if col == 0 else 'Many'} theoretical\n{'Low' if row == 0 else 'High'} coverage",
                         ha="center", va="center", fontsize=5.5, fontfamily="Arial", linespacing=1.15)
    dataset_title(diagram, "Baseline classification")
    for spine in diagram.spines.values():
        spine.set_visible(False)
    diagram.xaxis.label.set_size(6.5)
    diagram.yaxis.label.set_size(6.5)
    ax = add_axes_mm(fig, 92.0, 20.0, 62.0, 46.0)
    full = composition.query('cohort == "Figure 2 complete"')
    centers = np.arange(4)
    agreement = ["Full", "Dominant", "Partial", "Strong"]
    for center in centers[2:]:
        ax.add_patch(Rectangle((-0.22, center - 0.41), 1.48, 0.82, transform=ax.get_yaxis_transform(),
                               facecolor="#F2F4F6", edgecolor="none", clip_on=False, zorder=-1))
    for dataset_index, dataset in enumerate(DATASETS):
        rows = full.loc[full.dataset.eq(dataset)].set_index(["agreement", "group"])
        for center, name in zip(centers, agreement):
            position = center + (dataset_index - 0.5) * 0.35
            widths = rows.loc[name, "percent_group_given_agreement_defined"].reindex(["G1", "G2", "G3", "G4"]).to_numpy()
            left = 0.0
            for group, value in zip(["G1", "G2", "G3", "G4"], widths):
                ax.barh(position, value, left=left, height=0.30, color=GROUP_COLORS[group],
                        edgecolor="white", lw=0.35, zorder=2)
                if value >= 9.5:
                    annotate(ax, left + value / 2, position, f"{value:.0f}%")
                left += value
            total = int(rows.loc[(name, "G1"), "n_agreement"])
            annotate(ax, 1.03, position, f"{total:,}", transform=ax.get_yaxis_transform(), ha="left")
    annotate(ax, 1.03, 1.02, "Total", transform=ax.transAxes, ha="left", va="bottom")
    ax.set(xlim=(0, 100), ylim=(3.48, -0.48), xlabel="PSM composition (%)")
    ax.set_yticks(centers, agreement)
    ax.set_xticks(range(0, 101, 25))
    ax.tick_params(axis="y", length=0, pad=2)
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    set_category_ticks(ax, "y")
    dataset_title(ax, f"{DATASETS[0]} (top)  /  {DATASETS[1]} (bottom)")
    legend(fig, handles=[Patch(facecolor=GROUP_COLORS[g], label=g) for g in GROUP_COLORS],
           loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    export_panel(fig, "Figure2F")


def figure2g():
    counts = pd.read_csv(F2 / "tables/F_method_counts.tsv", sep="\t").set_index(["dataset", "Method", "category"])
    colors = {
        "No observed SDIs": "#A8ADB3",
        "Insufficient or ambiguous": "#D7E4EF",
        "Alternative-supported": "#A64B22",
        "True-supported": "#145A87",
    }
    fig, width, height = panel_figure("Figure2G")
    ax = add_axes_mm(fig, LONG_Y_MM + 6.0, 22.0, width - LONG_Y_MM - 10.0, height - 34.0)
    centers = np.arange(len(METHODS_NATIVE))
    for index, dataset in enumerate(DATASETS):
        rows = counts.loc[dataset]
        positions = centers + (index - 0.5) * 0.37
        categories = rows.n.unstack().loc[list(METHODS_NATIVE), list(colors)]
        percentages = categories.div(categories.sum(axis=1), axis=0) * 100
        left = np.zeros(len(METHODS_NATIVE))
        for category, color in colors.items():
            values = percentages[category].to_numpy()
            ax.barh(positions, values, left=left, height=0.31, color=color,
                    edgecolor="white", linewidth=0.3,
                    label=display_category(category) if index == 0 else None)
            left += values
    ax.set(xlim=(0, 100), ylim=(len(METHODS_NATIVE) - 0.5, -0.5), xlabel="Share of unique Top-1 errors")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(centers, METHODS_NATIVE)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    style_axes(ax)
    set_category_ticks(ax, "y")
    fig.text(0.5, 1 - 4.0 / height, "PXD000138 (top)  /  PXD031171 (bottom)",
             ha="center", va="top", fontsize=7, fontfamily="Arial")
    legend(fig, *ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2)
    export_panel(fig, "Figure2G")


def heatmap_accuracy(dataset, stem):
    acc = pd.read_csv(F2 / "tables/accuracy_across_disagreement_levels.csv")
    matrix = (acc[acc.dataset.eq(dataset)].pivot(index="method", columns="disagreement_class", values="accuracy")
              .reindex(index=METHODS_NATIVE, columns=CLASS_ORDER) * 100)
    fig, width, height = panel_figure(stem)
    ax = add_axes_mm(fig, LONG_Y_MM, 16.0, width - LONG_Y_MM - 14.0, height - 26.0)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(4), CLASS_SHORT)
    ax.set_yticks(range(len(METHODS_NATIVE)), METHODS_NATIVE)
    dataset_title(ax, dataset)
    ax.tick_params(length=0)
    set_category_ticks(ax, "x")
    set_category_ticks(ax, "y")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            heatmap_text(ax, j, i, f"{value:.1f}", color="white" if value > 80 else "#202B33")
    colorbar_ax_left = width - 12.0
    from pipelines.figures.nm_canvas import colorbar
    # vertical colorbar via dedicated axes
    canvas_w, canvas_h = fig.get_size_inches() * 25.4
    cax = fig.add_axes([colorbar_ax_left / canvas_w, 16.0 / canvas_h, 2.2 / canvas_w, (height - 26.0) / canvas_h])
    bar = fig.colorbar(image, cax=cax)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(length=1.6, width=0.5, labelsize=6, pad=1.2)
    bar.set_label("Localization accuracy (%)", fontsize=6, fontfamily="Arial")
    export_panel(fig, stem)


def suppfigure2c():
    frame = pd.read_csv(F2 / "tables/D1_candidate_distance_psm.csv")
    fig, width, height = panel_figure("SuppFigure2C")
    ax = add_axes_mm(fig, LEFT_MM + 4.0, BOTTOM_MM, width - LEFT_MM - RIGHT_MM - 4.0, height - BOTTOM_MM - 10.0)
    centers = np.arange(4)
    ymax = float(frame.nearest_candidate_distance.max()) + 1
    for index, dataset in enumerate(DATASETS):
        positions = centers + (index - 0.5) * 0.36
        values = [frame.loc[frame.dataset.eq(dataset) & frame.disagreement_class.eq(level),
                            "nearest_candidate_distance"].to_numpy() for level in CLASS_ORDER]
        color = DATASET_COLORS[dataset]
        violins = ax.violinplot(values, positions=positions, showextrema=False, widths=0.28)
        for body in violins["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor("black")
            body.set_linewidth(0.5)
            body.set_alpha(1)
        boxes = ax.boxplot(values, positions=positions, widths=0.12, showfliers=False,
                           patch_artist=True, manage_ticks=False,
                           medianprops={"color": "#17202A", "linewidth": 0.75},
                           whiskerprops={"linewidth": 0.5, "color": "black"},
                           capprops={"linewidth": 0.5, "color": "black"},
                           boxprops={"linewidth": 0.5, "edgecolor": "black"})
        for box in boxes["boxes"]:
            box.set_facecolor(color)
    ax.set(xlim=(-0.62, 3.62), ylim=(0, ymax), ylabel="Nearest distance (aa)")
    ax.set_yticks(np.arange(0, 21, 2.5))
    ax.set_xticks(centers, CLASS_SHORT)
    style_axes(ax)
    set_category_ticks(ax, "x")
    legend(fig, handles=[Patch(facecolor=DATASET_COLORS[d], edgecolor="black", label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2)
    export_panel(fig, "SuppFigure2C")


def suppfigure2f():
    counts = pd.read_csv(F2 / "tables/E3_threshold_sensitivity.tsv", sep="\t").set_index("dataset")
    fig, width, height = panel_figure("SuppFigure2F")
    ax = add_axes_mm(fig, LONG_Y_MM, 14.0, width - LONG_Y_MM - RIGHT_MM, height - 24.0)
    centers = np.arange(2)
    largest = int(max(counts.original.max(), counts.stricter.max()))
    xmax = int(np.ceil(largest * 1.18 / 1000) * 1000)
    for index, dataset in enumerate(DATASETS):
        values = [int(counts.loc[dataset, rule]) for rule in ("original", "stricter")]
        bars = ax.barh(centers + (index - 0.5) * 0.31, values, height=0.25,
                       color=DATASET_COLORS[dataset], label=dataset)
        for bar, value in zip(bars, values):
            annotate(ax, value, bar.get_y() + bar.get_height() / 2, f"{value:,}", ha="left")
    ax.set(xlim=(0, xmax), ylim=(1.46, -0.46), xlabel="Reference-supported errors")
    ax.set_yticks(centers, ["Original rule", "Stricter rule"])
    ax.set_xticks([0, 5000, 10000, 15000] if xmax <= 19000 else np.arange(0, xmax + 1, 5000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0"))
    style_axes(ax)
    set_category_ticks(ax, "y")
    legend(fig, loc="upper center", bbox_to_anchor=(0.55, 0.99), ncol=2)
    export_panel(fig, "SuppFigure2F")


def suppfigure2g():
    data = pd.read_csv(PAIR / "E2_accuracy_coverage.tsv", sep="\t")
    fig, width, height = panel_figure("SuppFigure2G")
    ax = add_axes_mm(fig, LEFT_MM + 4.0, 16.0, width - LEFT_MM - RIGHT_MM - 4.0, height - 26.0)
    for dataset, color in DATASET_COLORS.items():
        rows = data.loc[data.dataset.eq(dataset)].set_index("rule")
        curve = rows.loc[["Margin sweep", "Original"]].sort_values("coverage")
        ax.plot(curve.coverage, curve.accuracy, color=color, lw=0.75, marker="o", ms=2.2, label=dataset)
        for rule, fill in (("Original", color), ("Stricter", "white")):
            point = rows.loc[rule]
            ax.plot(point.coverage, point.accuracy, marker="o", ls="none", ms=4.2,
                    markeredgewidth=0.75, markeredgecolor=color, markerfacecolor=fill)
    ax.set(xlim=(0, 0.82), ylim=(0.9956, 1.0004),
           xlabel="All candidate pairs with a call", ylabel="Correct among called pairs")
    ax.set_xticks([i / 10 for i in range(9)])
    ax.set_yticks([0.996, 0.997, 0.998, 0.999, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    style_axes(ax)
    rule_handles = [
        Line2D([], [], color="#30343A", marker="o", lw=0.75, ms=2.2, label="Margin sweep"),
        Line2D([], [], color="#30343A", marker="o", ls="none", ms=4.2, label="Original rule"),
        Line2D([], [], color="#30343A", marker="o", ls="none", ms=4.2, markerfacecolor="white", label="Stricter rule"),
    ]
    rule_legend = legend(ax, handles=rule_handles, loc="lower left")
    ax.add_artist(rule_legend)
    legend(fig, handles=[Line2D([], [], color=DATASET_COLORS[d], marker="o", lw=0.75, ms=2.2, label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=2)
    export_panel(fig, "SuppFigure2G")


def suppfigure2h():
    data = pd.read_parquet(F2 / "plot_data/selected_minimum_count_pairs.parquet",
                           columns=["dataset", "psm_id", "theoretical_sdi_count", "sdi_coverage"])
    summary = pd.read_csv(SDI_SUMMARY).set_index("dataset")
    low, high, cut = "#9ECAE1", "#3182BD", "#B2182B"
    fig, width, height = panel_figure("SuppFigure2H")
    left, right, bottom, top = LEFT_MM, RIGHT_MM, BOTTOM_MM, 8.0
    gap_x, gap_y = 8.0, 12.0
    plot_w = (width - left - right - gap_x) / 2
    plot_h = (height - bottom - top - gap_y) / 2
    for row, dataset in enumerate(DATASETS):
        part = data[data.dataset.eq(dataset) & data.theoretical_sdi_count.gt(0)]
        row_summary = summary.loc[dataset]
        ax = add_axes_mm(fig, left, height - top - (row + 1) * plot_h - row * gap_y, plot_w, plot_h)
        counts = part.theoretical_sdi_count.value_counts().sort_index()
        ax.bar(counts.index, counts.to_numpy(), width=1.0,
               color=[low if value <= 3 else high for value in counts.index])
        ax.axvline(3.5, color=cut, linestyle="--", linewidth=0.75)
        ax.set(xlim=(-1, 31), xlabel="Theoretical SDI count", ylabel="PSMs")
        ax.set_xticks(np.arange(0, 31, 5))
        dataset_title(ax, f"{dataset}: theoretical SDI")
        style_axes(ax)
        legend(ax, handles=[
            Patch(facecolor=low, label=f"Low ≤3: {row_summary.theory_low_pct:.1f}%"),
            Patch(facecolor=high, label=f"High ≥4: {row_summary.theory_high_pct:.1f}%"),
            Line2D([], [], color=cut, linestyle="--", linewidth=0.75, label="Cut: ≤3 / ≥4"),
        ], loc="upper right")
        ax = add_axes_mm(fig, left + plot_w + gap_x, height - top - (row + 1) * plot_h - row * gap_y, plot_w, plot_h)
        edges = np.linspace(0, 1, 21)
        hist, _ = np.histogram(part.sdi_coverage, bins=edges)
        centers = (edges[:-1] + edges[1:]) / 2
        ax.bar(centers, hist, width=0.05, color=[low if x <= 0.2 else high for x in centers],
               edgecolor="white", linewidth=0.3)
        ax.axvline(0.2, color=cut, linestyle="--", linewidth=0.75)
        ax.set(xlim=(0, 1), xlabel="SDI coverage", ylabel="PSMs")
        dataset_title(ax, f"{dataset}: SDI coverage")
        style_axes(ax)
        legend(ax, handles=[
            Patch(facecolor=low, label=f"Low ≤20%: {row_summary.coverage_low_pct:.1f}%"),
            Patch(facecolor=high, label=f"High >20%: {row_summary.coverage_high_pct:.1f}%"),
            Line2D([], [], color=cut, linestyle="--", linewidth=0.75, label="Cut: 20%"),
        ], loc="upper right")
    export_panel(fig, "SuppFigure2H")


def main():
    figure2a()
    box_metric("Figure2B", F2 / "plot_data/psm_geometry.parquet", "mean_pair_jaccard", "Mean pairwise Jaccard")
    box_metric("Figure2C", F2 / "plot_data/psm_geometry.parquet", "mean_cleavage_density", "Diagnostic cleavage density")
    figure2d()
    figure2e()
    figure2f()
    figure2g()
    heatmap_accuracy("PXD000138", "SuppFigure2A")
    heatmap_accuracy("PXD031171", "SuppFigure2B")
    suppfigure2c()
    box_metric("SuppFigure2D", F2 / "plot_data/psm_sdi_metrics.parquet",
               "mean_pairwise_sdi_coverage", "Mean pairwise SDI coverage", show_counts=True)
    suppfigure2f()
    suppfigure2g()
    suppfigure2h()
    print("figure2 done")


if __name__ == "__main__":
    main()
