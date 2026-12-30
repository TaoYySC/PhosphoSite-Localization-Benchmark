"""Redraw Figure 3 and Supplementary Figure 3 panels from the unified T/P/TP tables."""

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
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from pipelines.figures.nm_canvas import (
    add_axes_mm, annotate, dataset_title, export_panel, legend, panel_figure,
    set_category_ticks, set_log_power_ticks, style_axes,
)
from pipelines.figures.nm_config import (
    BOTTOM_MM, DATASET_COLORS, DATASETS, LEFT_MM, LONG_Y_MM, RIGHT_MM, ROOT,
    display_category,
)

WS = ROOT / "Figure3_Figure4_TP_Definitions"
STRATEGIES = ("Baseline", "T", "P", "TP")
ROUTE_COLORS = {"T": "#3572A6", "P": "#8962A9", "TP": "#76628B"}


def figure3b():
    summary = pd.read_csv(WS / "Figure3_Reconstructed/analysis_summary.tsv", sep="\t")
    counts = {
        (row.dataset, row.strategy): int(row.theoretical)
        for row in summary[summary.analytical_unit.eq("pair")].itertuples(index=False)
    }
    fig, width, height = panel_figure("Figure3B")
    ax = add_axes_mm(fig, 18.0, BOTTOM_MM, width - 18.0 - 42.0, height - BOTTOM_MM - 10.0)
    positions = np.arange(4)
    for index, dataset in enumerate(DATASETS):
        values = [counts[dataset, strategy] for strategy in STRATEGIES]
        baseline = values[0]
        labels = [f"{baseline:,}"] + [f"{value:,} ({value / baseline - 1:+.1%})" for value in values[1:]]
        bars = ax.barh(positions + (index - 0.5) * 0.32, values, height=0.24,
                       color=DATASET_COLORS[dataset], label=dataset)
        for bar, label in zip(bars, labels):
            annotate(ax, bar.get_width(), bar.get_y() + bar.get_height() / 2, "  " + label, ha="left")
    ax.set_yticks(positions, STRATEGIES)
    ax.set(ylim=(3.48, -0.48), xlim=(0, 8_800_000), xlabel="Theoretical SDI instances")
    ax.set_xticks(np.arange(0, 8_000_001, 2_000_000))
    ax.tick_params(axis="x", labelsize=6)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    style_axes(ax)
    set_category_ticks(ax, "y")
    legend(fig, loc="upper center", bbox_to_anchor=(0.48, 0.99), ncol=2)
    export_panel(fig, "Figure3B")


def figure3_outcomes(dataset, stem):
    table = pd.read_csv(WS / "Figure3_E1_With_Baseline/summary.tsv", sep="\t")
    table = table[table.dataset.eq(dataset) & table.evidence_scope.eq("Complete expanded evidence")].copy()
    states = ["No observed SDIs", "Insufficient / ambiguous", "Alternative-supported", "True-supported"]
    labels = ["Baseline", "T", "P", "TP"]
    colors = ["#145A87", "#BB5719", "#D8DCE0"]
    categories = ["correct", "incorrect", "uncalled"]
    rows = []
    for state in states:
        for strategy in labels:
            rows.append(table[table.baseline_evidence_state.eq(state) & table.strategy.eq(strategy)].iloc[0])
    frame = pd.DataFrame(rows)
    fig, width, height = panel_figure(stem)
    ax = add_axes_mm(fig, 22.0, 16.0, width - 24.0, height - 28.0)
    y = np.arange(len(frame)) + np.repeat(np.arange(4) * 1.25, 4)
    start = np.zeros(len(y))
    for category, color in zip(categories, colors):
        widths = frame[f"{category}_pct"].to_numpy()
        ax.barh(y, widths, left=start, color=color, height=0.65, label=category.capitalize())
        for pos, x0, value in zip(y, start, widths):
            if value >= 9:
                annotate(ax, x0 + value / 2, pos, f"{value:.1f}%",
                         color="#24272A" if category == "uncalled" else "white")
        start += widths
    for index, state in enumerate(states):
        size = int(frame.iloc[4 * index].total_candidate_pairs)
        annotate(ax, 0, y[4 * index] - 0.95, f"{display_category(state)} (n = {size:,})", ha="left", va="center", fontsize=6)
    ax.set(xlim=(0, 100), ylim=(y[-1] + 0.63, -1.55), xlabel="Candidate pairs (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(y, labels * 4)
    ax.tick_params(axis="y", length=0)
    dataset_title(ax, dataset)
    style_axes(ax)
    set_category_ticks(ax, "y")
    legend(fig, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3)
    export_panel(fig, stem)


def figure3e():
    source = pd.read_csv(WS / "Figure3_F/Main_Figure3/Fig3F_PSM_resolution_source.tsv", sep="\t")
    rows = source.set_index(["dataset", "strategy"])
    fig, width, height = panel_figure("Figure3E")
    ax = add_axes_mm(fig, LEFT_MM, 24.0, width - LEFT_MM - 18.0, height - 38.0)
    centers = np.arange(3) * 2.3
    ax.axvline(0, color="#929BA4", linewidth=0.5, linestyle="--", zorder=0)
    for index, dataset in enumerate(DATASETS):
        color = DATASET_COLORS[dataset]
        for center, strategy in zip(centers, ("T", "P", "TP")):
            row = rows.loc[(dataset, strategy)]
            y = center + (index - 0.5) * 1.05
            new, lost = row.newly_correct, -row.lost_correct
            net, incorrect = row.net_correct_gain, row.change_in_incorrect
            ax.barh(y - 0.24, new, height=0.23, color=color)
            ax.barh(y - 0.24, lost, height=0.23, color=color, alpha=0.38)
            ax.scatter(net, y + 0.035, marker="D", s=12, color=color, zorder=3)
            ax.scatter(incorrect, y + 0.29, marker="o", s=16, facecolor="white",
                       edgecolor=color, linewidth=0.75, zorder=3)
            annotate(ax, new, y - 0.24, f"{new:+,.0f}".replace("-", "−"), ha="left")
            annotate(ax, lost, y - 0.24, f"{lost:+,.0f}".replace("-", "−"), ha="right")
            annotate(ax, net, y + 0.035, f" {net:+,.0f}".replace("-", "−"), ha="left")
            annotate(ax, incorrect, y + 0.29, f"  {incorrect:+,.0f}".replace("-", "−"), ha="left")
    ax.set(xlim=(-450, 2000), ylim=(5.55, -1.05), xlabel="Change in number of PSMs")
    ax.set_xticks(range(-400, 2001, 400))
    ax.set_yticks(centers, ("T", "P", "TP"))
    ax.tick_params(axis="y", length=0, pad=3)
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    set_category_ticks(ax, "y")
    legend(fig, handles=[Patch(facecolor=DATASET_COLORS[d], label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=2)
    legend(fig, handles=[
        Patch(facecolor="#505C6B", label="Newly correct"),
        Line2D([], [], color="#505C6B", marker="D", ls="none", ms=3.5, label="Net correct gain"),
        Patch(facecolor="#BDC1C7", label="Lost correct"),
        Line2D([], [], color="#505C6B", marker="o", markerfacecolor="white", ls="none", ms=3.5,
               label="Change in incorrect"),
    ], loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=2)
    export_panel(fig, "Figure3E")


def suppfigure3ab(dataset, stem):
    table = pd.read_csv(WS / "Figure3_Stratification_and_Recovery/recovery_loss_by_group.tsv", sep="\t")
    table = table[table.dataset.eq(dataset) & table.group.isin(["G1", "G2", "G3", "G4"])]
    table = table.set_index(["group", "strategy"])
    fig, width, height = panel_figure(stem)
    plot_h = 34.0
    axes = [
        add_axes_mm(fig, LEFT_MM + 2.0, 68.0, width - LEFT_MM - RIGHT_MM - 2.0, plot_h),
        add_axes_mm(fig, LEFT_MM + 2.0, 20.0, width - LEFT_MM - RIGHT_MM - 2.0, plot_h),
    ]
    groups = ["G1", "G2", "G3", "G4"]
    x = np.arange(4)
    specs = [
        (axes[0], "recovery", "Recovery rate (%)", "baseline_non_true_supported", 60),
        (axes[1], "loss", "Loss rate (%)", "baseline_true_supported", 20),
    ]
    for ax, endpoint, ylabel, denominator, limit in specs:
        for k, strategy in enumerate(("T", "P", "TP")):
            values = table.xs(strategy, level="strategy").loc[groups, endpoint + "_pct"].to_numpy()
            xx = x + (k - 1) * 0.295
            ok = np.isfinite(values)
            ax.bar(xx[ok], values[ok], width=0.24, color=ROUTE_COLORS[strategy], zorder=2)
            for xc, value in zip(xx, values):
                annotate(ax, xc, value if np.isfinite(value) else 0,
                         f"{value:.1f}" if np.isfinite(value) else "NA", va="bottom")
        counts = table.xs("T", level="strategy").loc[groups, denominator]
        ax.set(xlim=(-0.5, 3.5), ylim=(0, limit), ylabel=ylabel)
        ax.set_xticks(x, [f"{g}\n{int(n):,}" for g, n in zip(groups, counts)])
        ax.set_xlabel("Baseline group and eligible pair count")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        style_axes(ax, grid="y")
        set_category_ticks(ax, "x")
    dataset_title(axes[0], dataset)
    legend(fig, handles=[Patch(facecolor=ROUTE_COLORS[s], label=s) for s in ("T", "P", "TP")],
           loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3)
    export_panel(fig, stem)


def peak_groups():
    peaks = pd.read_parquet(
        WS / "Figure3_Supplementary_Final/tables/S3A_peak_assignments.parquet",
        columns=["dataset", "strategy", "assignment_scope", "TIC_percent", "abs_ppm"],
    )
    peaks = peaks[peaks.assignment_scope.isin(["Baseline diagnostic", "New diagnostic"])]
    return peaks.groupby(["dataset", "strategy"])


def suppfigure3c():
    groups = peak_groups()
    colors = {"Baseline": "#111111", "T": "#0072B2", "P": "#E69F00", "TP": "#CC79A7"}
    widths = {"Baseline": 0.75, "T": 0.75, "P": 0.9, "TP": 1.05}
    styles = {"PXD000138": "-", "PXD031171": "--"}
    labels = {"Baseline": "Baseline", "T": "T (new)", "P": "P (new)", "TP": "TP (new)"}
    fig, width, height = panel_figure("SuppFigure3C")
    ax = add_axes_mm(fig, LEFT_MM, 16.0, width - LEFT_MM - RIGHT_MM, height - 30.0)
    for strategy in ("TP", "P", "T", "Baseline"):
        for dataset in DATASETS:
            group = groups.get_group((dataset, strategy))
            values, counts = np.unique(group.TIC_percent, return_counts=True)
            fractions = np.cumsum(counts) / counts.sum()
            ax.step(np.r_[0.003, values, 100], np.r_[0, fractions, 1], where="post",
                    lw=widths[strategy], color=colors[strategy], ls=styles[dataset])
    ax.set(xscale="log", xlim=(0.03, 20), ylim=(0, 1.02),
           xlabel="Peak intensity (% original TIC)", ylabel="Cumulative fraction")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    style_axes(ax, grid="y")
    set_log_power_ticks(ax, [0.1, 1, 10], ["−1", "0", "1"])
    legend(fig, handles=[Line2D([], [], color=colors[s], lw=0.9, label=labels[s]) for s in STRATEGIES],
           loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=2)
    legend(fig, handles=[Line2D([], [], color="#6B7280", ls=styles[d], lw=0.75, label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.52, 0.90), ncol=2)
    export_panel(fig, "SuppFigure3C")


def suppfigure3d():
    groups = peak_groups()
    fig, width, height = panel_figure("SuppFigure3D")
    ax = add_axes_mm(fig, LEFT_MM + 2.0, BOTTOM_MM, width - LEFT_MM - RIGHT_MM - 2.0, height - BOTTOM_MM - 10.0)
    for index, dataset in enumerate(DATASETS):
        color = DATASET_COLORS[dataset]
        ppm = [groups.get_group((dataset, strategy)).abs_ppm.to_numpy() for strategy in STRATEGIES]
        parts = ax.boxplot(
            ppm, positions=np.arange(4) + (index - 0.5) * 0.32, widths=0.28,
            patch_artist=True, manage_ticks=False, showfliers=True,
            boxprops={"facecolor": to_rgba(color, 0.45), "edgecolor": color, "linewidth": 0.5},
            medianprops={"color": "#202B33", "linewidth": 0.75},
            whiskerprops={"linewidth": 0.5, "color": color},
            capprops={"linewidth": 0.5, "color": color},
            flierprops={"marker": ".", "markersize": 1, "markeredgewidth": 0,
                        "markerfacecolor": color, "alpha": 0.25},
        )
        for fliers in parts["fliers"]:
            fliers.set_rasterized(True)
    ax.set(xlim=(-0.5, 3.5), ylim=(0, 185), ylabel="Absolute mass error (ppm)")
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xticks(np.arange(4), ["Base", "T", "P", "TP"])
    style_axes(ax, grid="y")
    set_category_ticks(ax, "x")
    legend(fig, handles=[Patch(facecolor=DATASET_COLORS[d], label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=2)
    export_panel(fig, "SuppFigure3D")


def suppfigure3e():
    controls = pd.read_csv(WS / "Figure3_Supplementary_Final/tables/S3A_pair_level_controls_pooled.tsv", sep="\t")
    controls = controls.pivot(index=["dataset", "strategy"], columns="type", values="pair_match_rate")
    fig, width, height = panel_figure("SuppFigure3E")
    ax = add_axes_mm(fig, LEFT_MM + 2.0, 18.0, width - LEFT_MM - RIGHT_MM - 2.0, height - 32.0)
    for index, dataset in enumerate(DATASETS):
        rates = controls.loc[dataset].loc[["T", "P", "TP"]]
        positions = np.arange(3) + (index - 0.5) * 0.40
        ax.bar(positions - 0.09, 100 * rates.Target, width=0.16, color=DATASET_COLORS[dataset])
        ax.bar(positions + 0.09, 100 * rates.Shifted, width=0.16, facecolor="white",
               edgecolor=DATASET_COLORS[dataset], hatch="///", linewidth=0.5)
    ax.set(xlim=(-0.5, 2.5), ylim=(0, 100), ylabel="Pairs with ≥1 new match (%)")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(np.arange(3), ["T", "P", "TP"])
    style_axes(ax, grid="y")
    set_category_ticks(ax, "x")
    legend(fig, handles=[Patch(facecolor=DATASET_COLORS[d], label=d) for d in DATASETS],
           loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=2)
    legend(fig, handles=[
        Patch(facecolor="#687481", label="Target"),
        Patch(facecolor="white", edgecolor="#687481", hatch="///", label="Shifted ±5/10 Da"),
    ], loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=1)
    export_panel(fig, "SuppFigure3E")


def suppfigure3f():
    counts = pd.read_csv(WS / "Figure3_Updated/tables/upset.tsv", sep="\t")
    lookup = {(row.dataset, int(row.pattern)): int(row.n) for row in counts.itertuples(index=False)}
    fig, width, height = panel_figure("SuppFigure3F")
    ax = add_axes_mm(fig, LEFT_MM + 6.0, 8.0, width - LEFT_MM - RIGHT_MM - 6.0, height - 20.0)
    centers = np.arange(3)
    matrix_rows = np.array([-320, -640])
    ink = "#485363"
    ax.axhline(0, color="#89919B", lw=0.5, zorder=1)
    ymax = 5800
    for index, dataset in enumerate(DATASETS):
        values = [lookup[dataset, pattern] for pattern in (1, 2, 3)]
        bars = ax.bar(centers + (index - 0.5) * 0.30, values, width=0.26,
                      color=DATASET_COLORS[dataset], label=dataset, zorder=2)
        for bar, value in zip(bars, values):
            annotate(ax, bar.get_x() + bar.get_width() / 2, value, f"{value:,}", va="bottom")
    for center, pattern in zip(centers, (1, 2, 3)):
        members = [bool(pattern & bit) for bit in (1, 2)]
        if all(members):
            ax.vlines(center, *sorted(matrix_rows), color=ink, lw=0.75)
        ax.scatter([center, center], matrix_rows,
                   c=[ink if active else "#D4D8DF" for active in members], s=10, zorder=3)
    ax.set(xlim=(-0.48, 2.48), ylim=(-860, ymax), ylabel="Newly reference-supported pairs")
    ax.set_xticks([])
    ax.set_yticks([*matrix_rows, 0, 1000, 2000, 3000, 4000, 5000],
                  ["T", "P", "0", "1,000", "2,000", "3,000", "4,000", "5,000"])
    style_axes(ax)
    set_category_ticks(ax, "y")
    legend(fig, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=2)
    export_panel(fig, "SuppFigure3F")


def main():
    figure3b()
    figure3_outcomes("PXD000138", "Figure3C")
    figure3_outcomes("PXD031171", "Figure3D")
    figure3e()
    suppfigure3ab("PXD000138", "SuppFigure3A")
    suppfigure3ab("PXD031171", "SuppFigure3B")
    suppfigure3c()
    suppfigure3d()
    suppfigure3e()
    suppfigure3f()
    print("figure3 done")


if __name__ == "__main__":
    main()
