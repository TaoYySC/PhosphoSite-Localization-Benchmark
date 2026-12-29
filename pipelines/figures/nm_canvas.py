"""Fixed millimetre canvases, axes placement and vector export."""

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

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from pipelines.figures.nm_config import (
    ANNOTATION_PT, AXIS_LW, AXIS_TITLE_PT, CATEGORY_PT, COLORBAR_TITLE_PT,
    DATASET_TITLE_PT, DENSE_PT, FONT_FAMILY, GRID_LW, HEATMAP_PT, LEGEND_PT,
    MM, PANEL_DIR, PANEL_SIZE_MM, TICK_LENGTH_PT, TICK_LW, TICK_PT, apply_rc,
)


def mm_fig(width_mm, height_mm):
    apply_rc()
    fig = plt.figure(figsize=(width_mm / MM, height_mm / MM), facecolor="white")
    fig.set_size_inches(width_mm / MM, height_mm / MM, forward=True)
    return fig


def panel_figure(stem):
    width_mm, height_mm = PANEL_SIZE_MM[stem]
    return mm_fig(width_mm, height_mm), width_mm, height_mm


def add_axes_mm(fig, left, bottom, width, height):
    canvas_w, canvas_h = fig.get_size_inches() * MM
    return fig.add_axes([left / canvas_w, bottom / canvas_h, width / canvas_w, height / canvas_h])


def style_axes(ax, *, grid=None, hide_top_right=True):
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LW)
        spine.set_color("black")
    ax.tick_params(
        axis="both", which="major", width=TICK_LW, length=TICK_LENGTH_PT,
        labelsize=TICK_PT, pad=1.4, colors="black",
    )
    ax.tick_params(axis="both", which="minor", width=TICK_LW, length=TICK_LENGTH_PT * 0.6)
    if grid == "y":
        ax.grid(axis="y", color="#E6E6E6", linewidth=GRID_LW, zorder=0)
        ax.set_axisbelow(True)
    elif grid == "x":
        ax.grid(axis="x", color="#E6E6E6", linewidth=GRID_LW, zorder=0)
        ax.set_axisbelow(True)
    ax.xaxis.label.set_size(AXIS_TITLE_PT)
    ax.yaxis.label.set_size(AXIS_TITLE_PT)
    ax.xaxis.label.set_fontfamily(FONT_FAMILY)
    ax.yaxis.label.set_fontfamily(FONT_FAMILY)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(FONT_FAMILY)
        label.set_fontsize(TICK_PT)


def set_log_power_ticks(ax, ticks, exponents):
    """Draw 10^n tick labels in Arial without mathtext superscripts below 5 pt."""
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(["" for _ in ticks])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    for tick, exponent in zip(ticks, exponents):
        ax.annotate(
            "10",
            xy=(tick, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(-0.4, -3.4),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=TICK_PT,
            fontfamily=FONT_FAMILY,
            color="black",
            annotation_clip=False,
        )
        ax.annotate(
            str(exponent),
            xy=(tick, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(0.2, -1.1),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=DENSE_PT,
            fontfamily=FONT_FAMILY,
            color="black",
            annotation_clip=False,
        )
    ax.xaxis.labelpad = 11.0


def set_category_ticks(ax, axis="x"):
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for label in labels:
        label.set_fontsize(CATEGORY_PT)
        label.set_fontfamily(FONT_FAMILY)


def dataset_title(ax, text):
    ax.set_title(text, fontsize=DATASET_TITLE_PT, pad=3.0, fontfamily=FONT_FAMILY, fontweight="normal")


def legend(fig_or_ax, handles=None, labels=None, **kwargs):
    defaults = dict(
        frameon=False, fontsize=LEGEND_PT, handlelength=1.2, handletextpad=0.45,
        columnspacing=0.9, borderaxespad=0.2, labelspacing=0.28,
    )
    defaults.update(kwargs)
    if handles is None and labels is None:
        leg = fig_or_ax.legend(**defaults)
    elif labels is None:
        leg = fig_or_ax.legend(handles=handles, **defaults)
    else:
        leg = fig_or_ax.legend(handles, labels, **defaults)
    for text in leg.get_texts():
        text.set_fontfamily(FONT_FAMILY)
        text.set_fontsize(LEGEND_PT)
    if leg.get_title() is not None:
        leg.get_title().set_fontfamily(FONT_FAMILY)
        leg.get_title().set_fontsize(LEGEND_PT)
    return leg


def colorbar(fig, mappable, rect_mm, label, ticks=None, formatter=None):
    canvas_w, canvas_h = fig.get_size_inches() * MM
    left, bottom, width, height = rect_mm
    cax = fig.add_axes([left / canvas_w, bottom / canvas_h, width / canvas_w, height / canvas_h])
    bar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    bar.outline.set_linewidth(AXIS_LW)
    bar.outline.set_visible(True)
    if ticks is not None:
        bar.set_ticks(ticks)
    if formatter is not None:
        bar.ax.xaxis.set_major_formatter(formatter)
    bar.ax.tick_params(length=TICK_LENGTH_PT * 0.6, width=TICK_LW, labelsize=TICK_PT, pad=1.2)
    bar.set_label(label, fontsize=COLORBAR_TITLE_PT, labelpad=2.0, fontfamily=FONT_FAMILY)
    for text in bar.ax.get_xticklabels():
        text.set_fontfamily(FONT_FAMILY)
        text.set_fontsize(TICK_PT)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    return bar


def annotate(ax, x, y, text, **kwargs):
    defaults = dict(ha="center", va="center", fontsize=ANNOTATION_PT, fontfamily=FONT_FAMILY, color="black")
    defaults.update(kwargs)
    return ax.text(x, y, text, **defaults)


def heatmap_text(ax, x, y, text, color="black"):
    return ax.text(
        x, y, text, ha="center", va="center", fontsize=HEATMAP_PT,
        fontfamily=FONT_FAMILY, color=color,
    )


def dense_text(ax, x, y, text, **kwargs):
    defaults = dict(ha="center", va="center", fontsize=DENSE_PT, fontfamily=FONT_FAMILY, color="black")
    defaults.update(kwargs)
    return ax.text(x, y, text, **defaults)


def patches(mapping):
    return [Patch(facecolor=color, edgecolor="none", label=label) for label, color in mapping]


def axes_geometry_mm(fig):
    canvas_w, canvas_h = fig.get_size_inches() * MM
    records = []
    for index, ax in enumerate(fig.axes):
        box = ax.get_position()
        records.append({
            "axes_index": index,
            "left_mm": round(box.x0 * canvas_w, 3),
            "bottom_mm": round(box.y0 * canvas_h, 3),
            "width_mm": round(box.width * canvas_w, 3),
            "height_mm": round(box.height * canvas_h, 3),
            "right_mm": round(box.x1 * canvas_w, 3),
            "top_mm": round(box.y1 * canvas_h, 3),
        })
    return records


def export_panel(fig, stem):
    import json
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    width_mm, height_mm = PANEL_SIZE_MM[stem]
    fig.set_size_inches(width_mm / MM, height_mm / MM, forward=True)
    fig.canvas.draw()
    geometry = {
        "panel": stem,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "axes": axes_geometry_mm(fig),
    }
    (PANEL_DIR / f"{stem}.geometry.json").write_text(json.dumps(geometry, indent=2) + "\n", encoding="utf-8")
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(
            PANEL_DIR / f"{stem}{ext}",
            facecolor="white",
            edgecolor="none",
            bbox_inches=None,
            pad_inches=0.0,
            dpi=600 if ext == ".png" else None,
        )
    plt.close(fig)
    return PANEL_DIR / f"{stem}.pdf"


def luminance(color):
    rgb = np.asarray(color[:3], dtype=float)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(linear @ np.array([0.2126, 0.7152, 0.0722]))


def foreground_by_luminance(color):
    return "white" if luminance(color) < 0.179 else "black"
