"""Redraw Figure 5 and Supplementary Figure 5 from the frozen evaluation tables."""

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
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from pipelines.figures.nm_canvas import (
    add_axes_mm, annotate, colorbar, export_panel, foreground_by_luminance, heatmap_text,
    legend, panel_figure, set_category_ticks, style_axes,
)
from pipelines.figures.nm_config import LONG_Y_MM, ROOT

EVAL = ROOT / "Figure5_Prosit_Workspace/evaluation"
DATASETS = ["PXD007058", "PXD014525", "PXD028601", "PXD008707", "PXD013210", "PXD000759"]
COUNTS = dict(zip(DATASETS, [889, 316, 229, 2169, 916, 2587]))
METHODS = [
    "PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "DeepFLR",
    "DeepMS2", "PhosSight", "DeepRescore2", "Andromeda", "Prosit-PTM",
]
LABELS = ["DeepMS2-phospho" if method == "DeepMS2" else method for method in METHODS]
STRATEGIES = ("T", "P", "TP")
NA_COLOR = "#E5E7EB"
GAIN, LOSS = "#17658B", "#B65D24"
STRATEGY_COLORS = ("#17658B", "#8274AC", "#4D326D")
ROWS_5D = [
    ("PhosphoRS", "P>0.75", "PhosphoRS"),
    ("AScorePro", "AScore>=19", "AScorePro"),
    ("PTMProphet", "native 1%", "PTMProphet (1%)"),
    ("PTMProphet", "native 5%", "PTMProphet (5%)"),
    ("LuciPHOr2", "native 1%", "LuciPHOr2 (1%)"),
    ("LuciPHOr2", "native 5%", "LuciPHOr2 (5%)"),
    ("DeepFLR", "native 1%", "DeepFLR (1%)"),
    ("DeepFLR", "native 5%", "DeepFLR (5%)"),
    ("DeepMS2", "unique call", "DeepMS2-phospho"),
    ("PhosSight", "score>0.75", "PhosSight"),
    ("DeepRescore2", "P>0.75", "DeepRescore2"),
    ("Andromeda", "P>0.75", "Andromeda"),
    ("Prosit-PTM", "unique top", "Prosit-PTM"),
]


def delta_scale(bound):
    import matplotlib
    colors = matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 257))
    colors[128] = (1, 1, 1, 1)
    cmap = ListedColormap(colors, name="RdBu_r")
    cmap.set_bad(NA_COLOR)
    return TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), cmap


def matrix_for(frame, column):
    return (frame.pivot(index="method", columns="dataset", values=column)
            .reindex(index=METHODS, columns=DATASETS).to_numpy())


def cell_matrix(ax, matrix, norm, cmap, show_rows, sparse=None):
    for (y, x), value in np.ndenumerate(matrix):
        valid = np.isfinite(value)
        omitted = valid and sparse is not None and bool(sparse[x])
        color = "white" if omitted else (cmap(norm(value)) if valid else cmap.get_bad())
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=color, ec="#DDE1E4", lw=0.3))
        if omitted:
            ax.add_patch(Rectangle((x - 0.46, y - 0.44), 0.92, 0.88, fill=False,
                                   ec="#59616A", lw=0.5, ls=(0, (3.2, 2.2))))
            continue
        shown = f"{value:+.1f}" if valid else "NA"
        if valid and abs(value) == 100:
            shown = f"{value:+.0f}"
        if shown in ("+0.0", "-0.0"):
            shown = "0.0"
        heatmap_text(ax, x, y, shown, color=foreground_by_luminance(color if isinstance(color, tuple) else (1, 1, 1)))
    ax.set(xlim=(-0.5, len(DATASETS) - 0.5), ylim=(len(METHODS) - 0.5, -0.5),
           xticks=range(len(DATASETS)), yticks=range(len(METHODS)),
           yticklabels=LABELS if show_rows else [])
    ax.tick_params(length=0, labelsize=6, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    set_category_ticks(ax, "x")
    set_category_ticks(ax, "y")


def figure5a():
    accuracy = pd.read_csv(EVAL / "paired_accuracy.tsv", sep="\t")
    overall = accuracy[accuracy.dataset.isin(DATASETS)]
    bound = max(35, 5 * np.ceil(overall.delta_pp.abs().max() / 5))
    norm, cmap = delta_scale(bound)
    fig, width, height = panel_figure("Figure5A")
    left = LONG_Y_MM + 6.0
    plot_w = width - left - 4.0
    plot_h = 24.0
    gap = 5.0
    axes = []
    for index, strategy in enumerate(STRATEGIES):
        bottom = height - 8.0 - (index + 1) * plot_h - index * gap
        ax = add_axes_mm(fig, left, bottom, plot_w, plot_h)
        cell_matrix(ax, matrix_for(overall[overall.strategy.eq(strategy)], "delta_pp"), norm, cmap, True)
        ax.set_title(strategy, loc="left", fontsize=7, pad=1.5, fontfamily="Arial")
        if index < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels([f"{ds}\nn = {COUNTS[ds]:,}" for ds in DATASETS])
            set_category_ticks(ax, "x")
        axes.append(ax)
    mappable = __import__("matplotlib").cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar(fig, mappable, ((width - 52.0) / 2, 7.0, 52.0, 2.2), "Change in strict localization accuracy (pp)",
             ticks=[-bound, -bound / 2, 0, bound / 2, bound])
    export_panel(fig, "Figure5A")


def figure5b():
    accuracy = pd.read_csv(EVAL / "paired_accuracy.tsv", sep="\t")
    transitions = pd.read_csv(EVAL / "rescue_damage_transitions.tsv", sep="\t")
    micro = accuracy[accuracy.dataset.eq("Micro average")].set_index(["method", "strategy"])
    rows = []
    for strategy in STRATEGIES:
        for method in METHODS:
            part = transitions[transitions.strategy.eq(strategy) & transitions.method.eq(method)]
            correct = part.original_state.eq("Correct unique")
            correct_after = part.enhanced_state.eq("Correct unique")
            n = micro.loc[(method, strategy), "paired_n"]
            gain = part.loc[~correct & correct_after, "n"].sum()
            loss = part.loc[correct & ~correct_after, "n"].sum()
            rows.append(dict(strategy=strategy, method=method,
                             wrong_to_correct_pct=100 * gain / n,
                             correct_to_wrong_pct=100 * loss / n,
                             net_pp=100 * (gain - loss) / n))
    data = pd.DataFrame(rows)
    fig, width, height = panel_figure("Figure5B")
    left = LONG_Y_MM + 4.0
    plot_w = width - left - 8.0
    plot_h = 32.0
    gap = 7.0
    low = -data.correct_to_wrong_pct.max() - 1.5
    high = data.wrong_to_correct_pct.max() + 3.2
    y = np.arange(len(METHODS))
    axes = []
    for index, strategy in enumerate(STRATEGIES):
        bottom = height - 8.0 - (index + 1) * plot_h - index * gap
        ax = add_axes_mm(fig, left, bottom, plot_w, plot_h)
        part = data[data.strategy.eq(strategy)].set_index("method").loc[METHODS]
        ax.barh(y, part.wrong_to_correct_pct, height=0.66, color=GAIN)
        ax.barh(y, -part.correct_to_wrong_pct, height=0.66, color=LOSS)
        for i, row in enumerate(part.itertuples()):
            annotate(ax, row.wrong_to_correct_pct + 0.4, i, f"{row.net_pp:+.1f}%", ha="left")
        ax.axvline(0, color="#59636B", lw=0.5)
        ax.set(yticks=y, yticklabels=LABELS, ylim=(len(y) - 0.45, -0.55), xlim=(low, high))
        ax.set_xticks([-5, 0, 5, 10, 15, 20, 25])
        ax.tick_params(axis="y", length=0)
        ax.set_title(strategy, loc="left", fontsize=7, pad=1.5, fontfamily="Arial")
        style_axes(ax, grid="x")
        set_category_ticks(ax, "y")
        if index < 2:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Change in correct localizations (% of paired PSMs)")
        axes.append(ax)
    legend(fig, handles=[Patch(facecolor=GAIN, label="Wrong → correct"),
                         Patch(facecolor=LOSS, label="Correct → wrong")],
           loc="lower center", bbox_to_anchor=(0.55, 0.005), ncol=2)
    export_panel(fig, "Figure5B")


def figure5c():
    accuracy = pd.read_csv(EVAL / "paired_accuracy.tsv", sep="\t")
    macro = accuracy[accuracy.dataset.eq("Macro average")]
    fig, width, height = panel_figure("Figure5C")
    ax = add_axes_mm(fig, LONG_Y_MM + 4.0, 16.0, width - LONG_Y_MM - 8.0, height - 28.0)
    y_base = np.arange(len(METHODS))
    for shift, (strategy, color, marker) in enumerate(zip(STRATEGIES, STRATEGY_COLORS, ("o", "s", "D"))):
        subset = macro[macro.strategy.eq(strategy)].set_index("method").loc[METHODS]
        y = y_base + (shift - 1) * 0.23
        ax.hlines(y, subset.ci_low_pp, subset.ci_high_pp, colors=color, lw=0.5)
        ax.scatter(subset.delta_pp, y, marker=marker, c=color, s=12, zorder=3)
    ax.axvline(0, color="#59636B", lw=0.5)
    ax.set(yticks=y_base, yticklabels=LABELS, ylim=(len(METHODS) - 0.49, -0.51),
           xlabel="Dataset-average accuracy change (pp)")
    ax.tick_params(axis="y", length=0)
    style_axes(ax, grid="x")
    set_category_ticks(ax, "y")
    left_lim, right_lim = ax.get_xlim()
    right_lim = max(right_lim, float(macro.ci_high_pp.max()) + 0.8)
    left_lim = min(left_lim, float(macro.ci_low_pp.min()) - 0.6)
    ax.set_xlim(left_lim, right_lim)
    ax.set_xticks([-5, 0, 5, 10, 15, 20, 25])
    legend(fig, handles=[Line2D([], [], c=c, marker=m, lw=0.75, ms=3.2, label=s)
                         for s, c, m in zip(STRATEGIES, STRATEGY_COLORS, ("o", "s", "D"))],
           loc="lower center", bbox_to_anchor=(0.55, 0.01), ncol=3)
    export_panel(fig, "Figure5C")


def prosit_row():
    counts = pd.read_table(ROOT / "Figure5_Prosit_Workspace/figure5d_22ptm/prosit22_native_rule_tpe_counts.tsv")
    part = counts[counts.method.eq("Prosit-PTM") & counts.rule.eq("unique top")]
    original = int(part.loc[part.strategy.eq("Original") & part.call_source.eq("native call"), "unique_protein_sites"].iloc[0])
    row = {"method": "Prosit-PTM", "rule": "unique top", "Original": original}
    for strategy in STRATEGIES:
        sites = int(part.loc[part.strategy.eq(strategy) & part.call_source.eq("enhanced top"), "unique_protein_sites"].iloc[0])
        row[strategy] = sites
        row[strategy + "_delta"] = sites - original
    return row


def figure5d():
    summary = pd.read_table(ROOT / "figure5_real_dataset_flr/native_rule_coverage/nine_tools_native_rule_tpe_summary.tsv")
    summary = pd.concat([summary, pd.DataFrame([prosit_row()])], ignore_index=True).set_index(["method", "rule"])
    delta = np.full((len(ROWS_5D), 3), np.nan)
    pct = np.full((len(ROWS_5D), 3), np.nan)
    original = []
    for i, (method, rule, _) in enumerate(ROWS_5D):
        row = summary.loc[(method, rule)]
        original.append(int(row.Original))
        for j, strategy in enumerate(STRATEGIES):
            delta[i, j] = row[strategy + "_delta"]
            pct[i, j] = 100 * row[strategy + "_delta"] / row.Original
    import matplotlib
    colors = matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 257))
    colors[128] = (1, 1, 1, 1)
    cmap = ListedColormap(colors)
    norm = TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20)
    fig, width, height = panel_figure("Figure5D")
    ax = add_axes_mm(fig, 24.0, 18.0, 40.0, height - 30.0)
    for (y, x), value in np.ndenumerate(delta):
        color = cmap(norm(np.clip(pct[y, x], -20, 20)))
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=color, ec="#DDE1E4", lw=0.3))
        ink = foreground_by_luminance(color)
        heatmap_text(ax, x, y - 0.18, f"{int(value):+,}", color=ink)
        heatmap_text(ax, x, y + 0.22, f"({pct[y, x]:+.1f}%)", color=ink)
    ax.set(xlim=(-0.5, 2.5), ylim=(len(ROWS_5D) - 0.5, -0.5), xticks=range(3), yticks=range(len(ROWS_5D)))
    ax.set_xticklabels(STRATEGIES)
    ax.xaxis.tick_top()
    ax.set_yticklabels([label for _, _, label in ROWS_5D])
    ax.tick_params(length=0, pad=1.5, labelsize=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    set_category_ticks(ax, "x")
    set_category_ticks(ax, "y")
    for y, count in enumerate(original):
        annotate(ax, 2.58, y, f"{count:,}", ha="left", fontsize=5.5, color="#444444")
    annotate(ax, 2.58, -0.72, "Original", ha="left", va="bottom", fontsize=6, color="#444444")
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar(fig, mappable, (18.0, 6.5, 50.0, 2.2), "Change in localized phosphosites vs Original (%)",
             ticks=[-20, -10, 0, 10, 20])
    export_panel(fig, "Figure5D")


def suppfigure5a():
    groups = pd.read_csv(EVAL / "information_condition_accuracy.tsv", sep="\t")
    sizes = pd.read_csv(EVAL / "information_group_coverage.tsv", sep="\t")
    norm, cmap = delta_scale(100)
    fig, width, height = panel_figure("SuppFigure5A")
    left = LONG_Y_MM + 2.0
    gap_x, gap_y = 4.0, 10.0
    plot_w = (width - left - 3.0 - 2 * gap_x) / 3
    plot_h = 36.0
    for row, group in enumerate(("G2", "G3")):
        sparse = sizes[sizes.group.eq(group)].set_index("dataset").loc[DATASETS, "sparse"].to_numpy()
        for col, strategy in enumerate(STRATEGIES):
            ax = add_axes_mm(
                fig, left + col * (plot_w + gap_x),
                height - 8.0 - (row + 1) * plot_h - row * gap_y, plot_w, plot_h,
            )
            selection = groups[groups.strategy.eq(strategy) & groups.group.eq(group)]
            cell_matrix(ax, matrix_for(selection, "estimate"), norm, cmap, col == 0, sparse)
            if col != 0:
                ax.set_yticklabels([])
            ax.set_title(f"{group} · {strategy}", fontsize=7, pad=4, fontfamily="Arial")
            if row == 1:
                ax.set_xticklabels(DATASETS, rotation=48, ha="right", rotation_mode="anchor")
                set_category_ticks(ax, "x")
            else:
                ax.set_xticklabels([])
    mappable = __import__("matplotlib").cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar(fig, mappable, ((width - 52.0) / 2, 7.0, 52.0, 2.2), "Accuracy change (pp)", ticks=[-100, 0, 100])
    export_panel(fig, "SuppFigure5A")


def main():
    figure5a()
    figure5b()
    figure5c()
    figure5d()
    suppfigure5a()
    print("figure5 done")


if __name__ == "__main__":
    main()
