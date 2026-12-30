"""Global Nature Methods-style drawing configuration.

Every panel imports this module. Font sizes, line widths, colours, canvas
sizes and axes rectangles are defined here and are not overridden per panel.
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
from phosloc.paths import CODE as CODE_ROOT, DATA

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

ROOT = DATA
CODE = Path(__file__).resolve().parent
FONT_DIR = DATA / "results/nature_methods_style_figures/fonts"
SOURCE_PANELS = ROOT / "Figure1_Individual_Plots/unified_figure4_tp_definitions"
OUT = ROOT / "Figure1_Individual_Plots/nature_methods_style"
PANEL_DIR = OUT / "panels"
ASSEMBLED_DIR = OUT / "assembled"
REPORT_DIR = OUT / "reports"

MM = 25.4
PT_PER_MM = 72.0 / 25.4

FIGURE_WIDTH_MM = 180.0
OUTER_MARGIN_MM = 2.0
PANEL_GAP_MM = 4.0
FULL_WIDTH_MM = 176.0
TWO_COL_MM = 86.0
THREE_COL_MM = 56.0
FOUR_COL_MM = 41.0

FONT_FAMILY = "Arial"
PANEL_LABEL_PT = 8.0
PANEL_TITLE_PT = 7.0
DATASET_TITLE_PT = 7.0
AXIS_TITLE_PT = 6.5
TICK_PT = 6.0
CATEGORY_PT = 6.0
LEGEND_PT = 6.0
COLORBAR_TITLE_PT = 6.0
ANNOTATION_PT = 5.5
HEATMAP_PT = 5.0
DENSE_PT = 5.0

AXIS_LW = 0.5
TICK_LW = 0.5
TICK_LENGTH_MM = 1.0
TICK_LENGTH_PT = TICK_LENGTH_MM * PT_PER_MM
DATA_LW = 0.75
ERROR_LW = 0.5
GRID_LW = 0.3

LEFT_MM = 12.0
RIGHT_MM = 2.0
TOP_MM = 6.0
BOTTOM_MM = 11.0
LONG_Y_MM = 21.0
ROTATED_X_MM = 16.0
LEGEND_BAND_MM = 8.0
COLORBAR_BAND_MM = 12.0

DATASET_COLORS = {"PXD000138": "#3768A6", "PXD031171": "#E5A842"}
METHOD_COLORS = {
    "PhosphoRS": "#4E79A7",
    "AScorePro": "#F28E2B",
    "PTMProphet": "#59A14F",
    "LuciPHOr2": "#E15759",
    "DeepFLR": "#B07AA1",
    "DeepMS2-phospho": "#76B7B2",
    "PhosSight": "#EDC948",
    "DeepRescore2": "#9C755F",
    "MaxQuant": "#607080",
    "Prosit-PTM": "#FF9DA7",
}
METHODS_NATIVE = [
    "PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "DeepFLR",
    "DeepMS2-phospho", "PhosSight", "DeepRescore2", "MaxQuant", "Prosit-PTM",
]
METHODS_FIG4 = [
    "AScorePro", "Andromeda", "DeepFLR", "DeepMS2", "DeepRescore2",
    "LuciPHOr2", "PTMProphet", "PhosSight", "PhosphoRS", "Prosit-PTM",
]
METHODS_FIG5 = [
    "PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "DeepFLR",
    "DeepMS2", "PhosSight", "DeepRescore2", "Andromeda", "Prosit-PTM",
]
FIG5_LABELS = {
    "DeepMS2": "DeepMS2-phospho",
    "Andromeda": "MaxQuant",
}
METHOD_DISPLAY = {
    "Andromeda": "MaxQuant",
    "DeepMS2": "DeepMS2-phospho",
    "MaxQuant": "MaxQuant",
    "DeepMS2-phospho": "DeepMS2-phospho",
}
CATEGORY_DISPLAY = {
    "True-supported": "Reference-supported",
    "True-supported errors": "Reference-supported errors",
    "Newly true-supported pairs": "Newly reference-supported pairs",
}


def display_method(name):
    return METHOD_DISPLAY.get(str(name), str(name))


def display_category(name):
    return CATEGORY_DISPLAY.get(str(name), str(name))


CLASS_ORDER = [
    "Full consensus", "Dominant consensus", "Partial disagreement", "Strong disagreement",
]
CLASS_SHORT = ["Full", "Dominant", "Partial", "Strong"]
CLASS_COLORS = {
    "Full consensus": "#145A87",
    "Dominant consensus": "#73A8A3",
    "Partial disagreement": "#D8A847",
    "Strong disagreement": "#A64B22",
}
DATASETS = ("PXD000138", "PXD031171")
INK = "#202B33"

# Final panel canvas sizes in millimetres. Same-type panels share one size.
PANEL_SIZE_MM = {
    "Figure1B": (176.0, 68.0),
    "Figure1C": (176.0, 78.0),
    "Figure2A": (56.0, 78.0),
    "Figure2B": (56.0, 58.0),
    "Figure2C": (56.0, 58.0),
    "Figure2D": (86.0, 64.0),
    "Figure2E": (86.0, 64.0),
    "Figure2F": (176.0, 78.0),
    "Figure2G": (176.0, 118.0),
    "Figure3B": (176.0, 72.0),
    "Figure3C": (86.0, 108.0),
    "Figure3D": (86.0, 108.0),
    "Figure3E": (176.0, 86.0),
    "Figure4A": (176.0, 86.0),
    "Figure4B": (176.0, 108.0),
    "Figure5A": (176.0, 122.0),
    "Figure5B": (176.0, 138.0),
    "Figure5C": (86.0, 92.0),
    "Figure5D": (86.0, 124.0),
    "SuppFigure1A": (176.0, 118.0),
    "SuppFigure1B": (176.0, 118.0),
    "SuppFigure1C": (176.0, 78.0),
    "SuppFigure1D": (176.0, 148.0),
    "SuppFigure1E": (176.0, 148.0),
    "SuppFigure2A": (86.0, 78.0),
    "SuppFigure2B": (86.0, 78.0),
    "SuppFigure2C": (86.0, 62.0),
    "SuppFigure2D": (86.0, 58.0),
    "SuppFigure2F": (86.0, 56.0),
    "SuppFigure2G": (86.0, 68.0),
    "SuppFigure2H": (176.0, 108.0),
    "SuppFigure3A": (86.0, 118.0),
    "SuppFigure3B": (86.0, 118.0),
    "SuppFigure3C": (56.0, 68.0),
    "SuppFigure3D": (56.0, 62.0),
    "SuppFigure3E": (56.0, 72.0),
    "SuppFigure3F": (86.0, 72.0),
    "SuppFigure4A": (176.0, 168.0),
    "SuppFigure4B": (176.0, 108.0),
    "SuppFigure5A": (176.0, 136.0),
}


def register_fonts():
    for name in ("Arial.TTF", "Arialbd.TTF", "Ariali.TTF", "Arialbi.TTF"):
        path = FONT_DIR / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    regular = font_manager.findfont(FONT_FAMILY, fallback_to_default=False)
    bold = font_manager.findfont(
        font_manager.FontProperties(family=FONT_FAMILY, weight="bold"),
        fallback_to_default=False,
    )
    if "Arial" not in Path(regular).name and "arial" not in Path(regular).name.lower():
        raise RuntimeError(f"Arial regular font not found: {regular}")
    return regular, bold


def apply_rc():
    register_fonts()
    mpl.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": TICK_PT,
        "font.weight": "normal",
        "axes.labelsize": AXIS_TITLE_PT,
        "axes.titlesize": DATASET_TITLE_PT,
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT,
        "legend.title_fontsize": LEGEND_PT,
        "axes.linewidth": AXIS_LW,
        "xtick.major.width": TICK_LW,
        "ytick.major.width": TICK_LW,
        "xtick.minor.width": TICK_LW,
        "ytick.minor.width": TICK_LW,
        "xtick.major.size": TICK_LENGTH_PT,
        "ytick.major.size": TICK_LENGTH_PT,
        "xtick.minor.size": TICK_LENGTH_PT * 0.6,
        "ytick.minor.size": TICK_LENGTH_PT * 0.6,
        "lines.linewidth": DATA_LW,
        "grid.linewidth": GRID_LW,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "pdf.use14corefonts": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
    })
