"""Redraw Figure 4 and Supplementary Figure 4 from the strict held-out tables."""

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

import json

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter, PercentFormatter

from pipelines.figures.nm_canvas import (
    add_axes_mm, annotate, colorbar, dataset_title, export_panel, foreground_by_luminance,
    heatmap_text, legend, panel_figure, set_category_ticks, style_axes,
)
from pipelines.figures.nm_config import DATASET_COLORS, DATASETS, METHODS_FIG4, ROOT, display_method

RESULTS = ROOT / "results/unified_strict_accuracy/figure4"
METHODS = METHODS_FIG4
STRATEGIES = ("T", "P", "TP")
GROUPS = ("G2", "G3")
OUTCOMES = ("Fully rescued", "Partially improved", "Unchanged", "Worsened")
OUTCOME_COLORS = dict(zip(OUTCOMES, ("#2679A8", "#80B5D1", "#727D86", "#B55A32")))
PANELS = (("PXD000138", "G2"), ("PXD031171", "G2"), ("PXD000138", "G3"), ("PXD031171", "G3"))


def signed(value, decimals=2):
    label = f"{value:+.{decimals}f}" if value else f"{value:.{decimals}f}"
    return label.replace("-", "−")


def rank_label(rank):
    value = float(rank)
    return f"{int(value)}" if value.is_integer() else f"{value:.1f}"


def heldout_counts():
    return {
        tuple(key.split("|")): count
        for key, count in json.loads((RESULTS / "inputs/cohort_summary.json").read_text())["heldout_g2_g3"].items()
    }


def figure4a():
    results = pd.read_csv(RESULTS / "results/paired_accuracy.tsv", sep="\t")
    expected = heldout_counts()
    norm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=65)
    cmap = LinearSegmentedColormap.from_list("combined_gain", ["#226B98", "#FFFFFF", "#BD6654"], N=257)
    fig, width, height = panel_figure("Figure4A")
    ax = add_axes_mm(fig, 22.0, 16.0, width - 24.0, height - 20.0)
    block_width, block_gap = 4, 0.32
    total = 4 * block_width + 3 * block_gap
    ax.set(xlim=(-1.78, total), ylim=(len(METHODS), -2.35))
    ax.set_axis_off()
    for row, method in enumerate(METHODS):
        annotate(ax, -1.78, row + 0.5, display_method(method), ha="left", fontsize=6)
    blocks = [((dataset, group), results[results.dataset.eq(dataset) & results.group.eq(group)])
              for dataset in DATASETS for group in GROUPS]
    for block, ((dataset, group), rows) in enumerate(blocks):
        offset = block * (block_width + block_gap)
        values = rows.pivot(index="method", columns="source", values="gain").loc[list(METHODS), list(STRATEGIES)] * 100
        original = rows.groupby("method").original_accuracy.first()
        for column, title in enumerate(("Original", *STRATEGIES)):
            annotate(ax, offset + column + 0.5, -0.42, title, fontsize=5.5)
        annotate(ax, offset + block_width / 2, -1.05, f"{group}  |  n = {expected[dataset, group]:,}", fontsize=6)
        if block % 2 == 0:
            left, right = offset, offset + 2 * block_width + block_gap
            ax.plot([left + 0.2, right - 0.2], [-1.42, -1.42], color="#9AA3AB", lw=0.5, clip_on=False)
            annotate(ax, (left + right) / 2, -1.82, dataset, fontsize=7)
        for row, method in enumerate(METHODS):
            annotate(ax, offset + 0.5, row + 0.5, f"{original.at[method]:.2%}", fontsize=5)
            for column, strategy in enumerate(STRATEGIES, 1):
                value = values.at[method, strategy]
                color = cmap(norm(value))
                ax.add_patch(FancyBboxPatch(
                    (offset + column + 0.023, row + 0.052), 0.954, 0.896,
                    boxstyle="round,pad=0,rounding_size=.042", facecolor=color, edgecolor="none",
                ))
                heatmap_text(ax, offset + column + 0.5, row + 0.5, signed(value),
                             color=foreground_by_luminance(color))
    mappable = __import__("matplotlib").cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar(fig, mappable, (62.0, 6.5, 52.0, 2.4), "Paired localization accuracy change (pp)",
             ticks=[-15, -10, -5, 0, 20, 40, 65],
             formatter=FuncFormatter(lambda value, _: signed(value, 0)))
    export_panel(fig, "Figure4A")


def figure4b():
    source = pd.read_csv(RESULTS / "results/correct_method_distributions.tsv", sep="\t")
    positions = np.arange(len(METHODS) + 1)
    conditions = {"Original": ("Original", "#727D86"), "TP": ("Enhanced (TP)", "#2679A8")}
    fig, width, height = panel_figure("Figure4B")
    left, right, bottom, top = 14.0, 4.0, 16.0, 12.0
    gap_x, gap_y = 6.0, 12.0
    plot_w = (width - left - right - gap_x) / 2
    plot_h = (height - bottom - top - gap_y) / 2
    axes = []
    for row, group in enumerate(GROUPS):
        for col, dataset in enumerate(DATASETS):
            ax = add_axes_mm(fig, left + col * (plot_w + gap_x),
                             height - top - (row + 1) * plot_h - row * gap_y, plot_w, plot_h)
            subset = source[source.dataset.eq(dataset) & source.group.eq(group)]
            total = None
            for index, (condition, (label, color)) in enumerate(conditions.items()):
                part = subset[subset.condition.eq(condition)].set_index("correct_tools").loc[positions]
                total = int(part.total_psms.iloc[0])
                ax.bar(positions + (index - 0.5) * 0.32, part.percent, width=0.29,
                       label=label, color=color, zorder=2)
            dataset_title(ax, f"{dataset} · {group}   (n = {total:,})")
            ax.set(xlim=(-0.55, len(METHODS) + 0.55), ylim=(0, 50), xticks=positions,
                   yticks=np.arange(0, 51, 10))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            style_axes(ax, grid="y")
            if col == 1:
                ax.tick_params(axis="y", labelleft=False, left=False)
                ax.spines["left"].set_visible(False)
            else:
                ax.set_ylabel("PSMs (%)")
            if row == 0:
                ax.tick_params(axis="x", labelbottom=False)
            axes.append(ax)
    fig.text(0.52, 8.0 / height, "Number of correctly localizing tools",
             ha="center", va="center", fontsize=6.5, fontfamily="Arial")
    legend(fig, *axes[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(0.52, 0.995), ncol=2)
    export_panel(fig, "Figure4B")


def ribbon(x0, x1, left_top, right_top, height, color):
    a, b = x0 + (x1 - x0) * 0.43, x1 - (x1 - x0) * 0.43
    vertices = [
        (x0, left_top), (a, left_top), (b, right_top), (x1, right_top),
        (x1, right_top - height), (b, right_top - height),
        (a, left_top - height), (x0, left_top - height), (x0, left_top),
    ]
    codes = [MplPath.MOVETO, *([MplPath.CURVE4] * 3), MplPath.LINETO,
             *([MplPath.CURVE4] * 3), MplPath.CLOSEPOLY]
    return PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.73)


def rank_blocks(counts, n, gap=0.028):
    blocks = {}
    top = 0.98
    for rank, count in counts.sort_index().items():
        height = 0.68 * count / n
        blocks[rank] = (top - height, top)
        top -= height + gap
    return blocks


def place_labels(ax, blocks, label_x, align, node_x, min_px):
    records = []
    for rank, (node_bottom, node_top) in blocks.items():
        records.append((rank, (node_bottom + node_top) / 2))
    records.sort(key=lambda item: -item[1])
    display = [ax.transData.transform((0, y))[1] for _, y in records]
    for index in range(1, len(display)):
        display[index] = min(display[index], display[index - 1] - min_px)
    floor = ax.transData.transform((0, min(edge[0] for edge in blocks.values()) - 0.03))[1]
    ceiling = ax.transData.transform((0, 0.975))[1]
    nodes = list(display)
    display[0] = min(display[0], ceiling)
    for index in range(1, len(display)):
        display[index] = min(nodes[index], display[index - 1] - min_px)
    if display and display[-1] < floor:
        display[-1] = floor
        for index in range(len(display) - 2, -1, -1):
            display[index] = max(display[index], display[index + 1] + min_px)
        if display[0] > ceiling:
            span = ceiling - floor
            step = min(min_px, span / max(len(display) - 1, 1))
            display[0] = ceiling
            for index in range(1, len(display)):
                display[index] = display[index - 1] - step
    inverse = ax.transData.inverted()
    for (rank, node_y), pixel in zip(records, display):
        y = inverse.transform((0, pixel))[1]
        annotate(ax, label_x, y, rank_label(rank), ha=align, fontsize=5)
        if abs(y - node_y) > 0.012:
            ax.plot([node_x, label_x], [node_y, y], color="#8A939B", lw=0.45, zorder=2, clip_on=False)


def draw_alluvial(fig, bounds, rows, dataset, group):
    left, bottom, width, height = bounds
    ax = add_axes_mm(fig, left, bottom + 0.13 * height, width, 0.75 * height)
    summary = add_axes_mm(fig, left, bottom, width, 0.11 * height)
    n = int(rows["count"].sum())
    original = rows.groupby("original_rank")["count"].sum()
    enhanced = rows.groupby("tp_rank")["count"].sum()
    left_blocks, right_blocks = rank_blocks(original, n), rank_blocks(enhanced, n)
    left_top = {rank: edges[1] for rank, edges in left_blocks.items()}
    right_top = {rank: edges[1] for rank, edges in right_blocks.items()}
    lowest = min(edge[0] for edge in (*left_blocks.values(), *right_blocks.values()))
    ax.set(xlim=(0, 1), ylim=(min(lowest - 0.04, 0.0), 1.16))
    ax.set_axis_off()
    annotate(ax, 0.0, 1.125, f"{dataset} · {group}", ha="left", va="bottom", fontsize=7)
    annotate(ax, 0.0, 1.005, "Original rank", ha="left", va="bottom", fontsize=6)
    annotate(ax, 1.0, 1.005, "Enhanced rank (TP)", ha="right", va="bottom", fontsize=6)
    left_node, right_node, node_width = 0.30, 0.685, 0.016
    for row in rows.sort_values(["original_rank", "tp_rank"]).itertuples(index=False):
        ribbon_height = 0.68 * row.count / n
        ax.add_patch(ribbon(left_node + node_width, right_node, left_top[row.original_rank],
                            right_top[row.tp_rank], ribbon_height, OUTCOME_COLORS[row.outcome]))
        left_top[row.original_rank] -= ribbon_height
        right_top[row.tp_rank] -= ribbon_height
    for counts, blocks, x, label_x, align in (
        (original, left_blocks, left_node, 0.285, "right"),
        (enhanced, right_blocks, right_node, 0.715, "left"),
    ):
        for rank, (node_bottom, node_top) in blocks.items():
            node_color = OUTCOME_COLORS["Fully rescued"] if float(rank) == 1 else "#4D5B65"
            ax.add_patch(Rectangle((x, node_bottom), node_width, node_top - node_bottom,
                                   facecolor=node_color, zorder=3))
        fig.canvas.draw()
        min_px = 5.0 * fig.dpi / 72.0 * 1.45
        place_labels(ax, blocks, label_x, align, x if align == "right" else x + node_width, min_px)
    outcome_counts = rows.groupby("outcome")["count"].sum().reindex(OUTCOMES, fill_value=0)
    summary.set(xlim=(0, 1), ylim=(0, 1))
    summary.set_axis_off()
    cursor = left_node
    bar_width = right_node + node_width - left_node
    for outcome, count in outcome_counts.items():
        fraction = count / n
        segment = bar_width * fraction
        summary.add_patch(Rectangle((cursor, 0.20), segment, 0.60, facecolor=OUTCOME_COLORS[outcome],
                                    edgecolor="none"))
        cursor += segment
        if outcome != OUTCOMES[-1]:
            summary.plot([cursor, cursor], [0.20, 0.80], color="white", linewidth=0.5)


def suppfigure4a():
    transitions = pd.read_csv(RESULTS / "results/rank_transition_counts.tsv", sep="\t")
    fig, width, height = panel_figure("SuppFigure4A")
    positions = (
        (6.0, 86.0, 80.0, 72.0),
        (90.0, 86.0, 80.0, 72.0),
        (6.0, 12.0, 80.0, 72.0),
        (90.0, 12.0, 80.0, 72.0),
    )
    for bounds, (dataset, group) in zip(positions, PANELS):
        part = transitions[transitions.dataset.eq(dataset) & transitions.group.eq(group)]
        draw_alluvial(fig, bounds, part, dataset, group)
    legend(fig, handles=[Patch(facecolor=OUTCOME_COLORS[o], label=o) for o in OUTCOMES],
           loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4)
    export_panel(fig, "SuppFigure4A")


def suppfigure4b():
    best = pd.read_csv(RESULTS / "results/best_accuracy.tsv", sep="\t")
    data = best.set_index(["group", "dataset"])
    fig, width, height = panel_figure("SuppFigure4B")
    ax = add_axes_mm(fig, 42.0, 18.0, 108.0, height - 36.0)
    ticks, methods = [], []
    for group_index, group in enumerate(GROUPS):
        start = group_index * 5.35
        annotate(ax, -0.02, start + 1.73, group, transform=ax.get_yaxis_transform(),
                 ha="right", va="center", fontsize=6)
        for index, dataset in enumerate(DATASETS):
            color = DATASET_COLORS[dataset]
            y = start + index * 2.45
            row = data.loc[(group, dataset)]
            positions = [y, y + 1]
            values = 100 * np.array([row.original_accuracy, row.enhanced_accuracy])
            ax.barh(positions[0], values[0], height=0.53, facecolor="white",
                    edgecolor=color, hatch="///", linewidth=0.5, zorder=2)
            ax.barh(positions[1], values[1], height=0.53, color=color, zorder=2)
            ticks.extend(positions)
            methods.extend([
                display_method(row.original_method),
                f"{display_method(row.enhanced_method)} + {row.enhanced_source}",
            ])
            for position, value in zip(positions, values):
                annotate(ax, value, position, f"  {value:.2f}%", ha="left")
            annotate(ax, 1.02, y + 0.5, f"{signed(row.difference_pp)} pp",
                     transform=ax.get_yaxis_transform(), ha="left", fontsize=5.5)
    ax.axhline(4.40, color="#DEE3E8", linewidth=0.5)
    ax.set(xlim=(0, 100), ylim=(9.42, -0.47), xlabel="Strict localization accuracy")
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(ticks, methods)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    style_axes(ax, grid="x")
    ax.spines["left"].set_visible(False)
    set_category_ticks(ax, "y")
    legend(fig, handles=[Patch(facecolor=DATASET_COLORS[d], label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.55, 0.995), ncol=2)
    legend(fig, handles=[
        Patch(facecolor="white", edgecolor="#586374", hatch="///", label="Best original"),
        Patch(facecolor="#586374", label="Best enhanced"),
    ], loc="upper center", bbox_to_anchor=(0.55, 0.94), ncol=2)
    export_panel(fig, "SuppFigure4B")


def main():
    figure4a()
    figure4b()
    suppfigure4a()
    suppfigure4b()
    print("figure4 done")


if __name__ == "__main__":
    main()
