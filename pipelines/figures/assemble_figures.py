"""Assemble 180 mm figures from independently drawn panels at 100% size."""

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

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf._page import PageObject

from pipelines.figures.nm_canvas import mm_fig
from pipelines.figures.nm_config import (
    ASSEMBLED_DIR, FIGURE_WIDTH_MM, FONT_FAMILY, MM, OUTER_MARGIN_MM, PANEL_DIR,
    PANEL_GAP_MM, PANEL_LABEL_PT, PANEL_SIZE_MM,
)

# Assembly uses the current source-panel identities. Manuscript lettering is
# recorded in the report; panel files keep the source-folder names.
LAYOUTS = {
    "Figure1": [
        [("Figure1B", "b")],
        [("Figure1C", "c")],
    ],
    "Figure2": [
        [("Figure2A", "a"), ("Figure2B", "b"), ("Figure2C", "c")],
        [("Figure2D", "d"), ("Figure2E", "e")],
        [("Figure2F", "f")],
        [("Figure2G", "g")],
    ],
    "Figure3": [
        [("Figure3B", "b")],
        [("Figure3C", "c"), ("Figure3D", "d")],
        [("Figure3E", "e")],
    ],
    "Figure4": [
        [("Figure4A", "a")],
        [("Figure4B", "b")],
    ],
    "Figure5": [
        [("Figure5A", "a")],
        [("Figure5B", "b")],
        [("Figure5C", "c"), ("Figure5D", "d")],
    ],
    "SuppFigure1": [
        [("SuppFigure1A", "a")],
        [("SuppFigure1B", "b")],
        [("SuppFigure1C", "c")],
        [("SuppFigure1D", "d")],
        [("SuppFigure1E", "e")],
    ],
    "SuppFigure2": [
        [("SuppFigure2A", "a"), ("SuppFigure2B", "b")],
        [("SuppFigure2C", "c"), ("SuppFigure2D", "d")],
        [("SuppFigure2F", "e"), ("SuppFigure2G", "f")],
        [("SuppFigure2H", "g")],
    ],
    "SuppFigure3": [
        [("SuppFigure3A", "a"), ("SuppFigure3B", "b")],
        [("SuppFigure3C", "c"), ("SuppFigure3D", "d"), ("SuppFigure3E", "e")],
        [("SuppFigure3F", "f")],
    ],
    "SuppFigure4": [
        [("SuppFigure4A", "a")],
        [("SuppFigure4B", "b")],
    ],
    "SuppFigure5": [
        [("SuppFigure5A", "a")],
    ],
}

LABEL_BAND_MM = 4.0
PT = 72.0 / 25.4
SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def row_width(row):
    widths = [PANEL_SIZE_MM[stem][0] for stem, _ in row]
    return sum(widths) + PANEL_GAP_MM * (len(row) - 1)


def figure_height(rows):
    height = OUTER_MARGIN_MM
    for row in rows:
        height += LABEL_BAND_MM + max(PANEL_SIZE_MM[stem][1] for stem, _ in row) + PANEL_GAP_MM
    return height - PANEL_GAP_MM + OUTER_MARGIN_MM


def placements_for(rows):
    canvas_h = figure_height(rows)
    y = OUTER_MARGIN_MM
    placements = []
    for row in rows:
        x = OUTER_MARGIN_MM
        row_h = max(PANEL_SIZE_MM[stem][1] for stem, _ in row)
        for stem, label in row:
            width_mm, height_mm = PANEL_SIZE_MM[stem]
            placements.append({
                "panel": stem,
                "label": label,
                "x_mm": x,
                "y_top_mm": y + LABEL_BAND_MM,
                "label_y_mm": y + 3.1,
                "width_mm": width_mm,
                "height_mm": height_mm,
            })
            x += width_mm + PANEL_GAP_MM
        y += LABEL_BAND_MM + row_h + PANEL_GAP_MM
    return canvas_h, placements


def letter_overlay(canvas_h, placements, path):
    fig = mm_fig(FIGURE_WIDTH_MM, canvas_h)
    fig.patch.set_alpha(0.0)
    for item in placements:
        fig.text(
            item["x_mm"] / FIGURE_WIDTH_MM,
            1 - item["label_y_mm"] / canvas_h,
            item["label"],
            fontsize=PANEL_LABEL_PT,
            fontweight="bold",
            fontfamily=FONT_FAMILY,
            ha="left",
            va="baseline",
            color="black",
        )
    fig.savefig(path, facecolor="none", edgecolor="none", transparent=True,
                bbox_inches=None, pad_inches=0.0)
    plt.close(fig)


def assemble_pdf(name, canvas_h, placements):
    page_w = FIGURE_WIDTH_MM * PT
    page_h = canvas_h * PT
    page = PageObject.create_blank_page(width=page_w, height=page_h)
    for item in placements:
        panel = PdfReader(str(PANEL_DIR / f"{item['panel']}.pdf")).pages[0]
        panel_w = float(panel.mediabox.width)
        panel_h = float(panel.mediabox.height)
        expected_w = item["width_mm"] * PT
        expected_h = item["height_mm"] * PT
        if abs(panel_w - expected_w) > 0.3 or abs(panel_h - expected_h) > 0.3:
            raise RuntimeError(
                f"{item['panel']} PDF size {panel_w:.2f}x{panel_h:.2f} pt "
                f"differs from {expected_w:.2f}x{expected_h:.2f} pt"
            )
        x = item["x_mm"] * PT
        y = (canvas_h - item["y_top_mm"] - item["height_mm"]) * PT
        page.merge_transformed_page(panel, Transformation().translate(x, y))
    overlay_path = ASSEMBLED_DIR / f".{name}_labels.pdf"
    letter_overlay(canvas_h, placements, overlay_path)
    overlay = PdfReader(str(overlay_path)).pages[0]
    page.merge_page(overlay)
    overlay_path.unlink(missing_ok=True)
    writer = PdfWriter()
    writer.add_page(page)
    out = ASSEMBLED_DIR / f"{name}.pdf"
    with out.open("wb") as handle:
        writer.write(handle)
    return out


def svg_length_to_mm(value, fallback):
    if value is None:
        return fallback
    match = re.fullmatch(r"([0-9.]+)(pt|mm|px|in)?", value.strip())
    if not match:
        return fallback
    number = float(match.group(1))
    unit = match.group(2) or "px"
    if unit == "mm":
        return number
    if unit == "pt":
        return number * 25.4 / 72.0
    if unit == "in":
        return number * 25.4
    return number * 25.4 / 96.0


def assemble_svg(name, canvas_h, placements):
    root = ET.Element(f"{{{SVG_NS}}}svg", {
        "width": f"{FIGURE_WIDTH_MM:.3f}mm",
        "height": f"{canvas_h:.3f}mm",
        "viewBox": f"0 0 {FIGURE_WIDTH_MM:.3f} {canvas_h:.3f}",
        "version": "1.1",
    })
    for item in placements:
        panel_path = PANEL_DIR / f"{item['panel']}.svg"
        panel_root = ET.parse(panel_path).getroot()
        panel_w = svg_length_to_mm(panel_root.get("width"), item["width_mm"])
        panel_h = svg_length_to_mm(panel_root.get("height"), item["height_mm"])
        if abs(panel_w - item["width_mm"]) > 0.1 or abs(panel_h - item["height_mm"]) > 0.1:
            raise RuntimeError(
                f"{item['panel']} SVG size {panel_w:.3f}x{panel_h:.3f} mm "
                f"differs from {item['width_mm']:.3f}x{item['height_mm']:.3f} mm"
            )
        group = ET.SubElement(root, f"{{{SVG_NS}}}g", {
            "transform": f"translate({item['x_mm']:.3f} {item['y_top_mm']:.3f})",
            "id": item["panel"],
        })
        # Nested SVG keeps the panel coordinate system and editable text.
        nested = ET.SubElement(group, f"{{{SVG_NS}}}svg", {
            "x": "0",
            "y": "0",
            "width": f"{item['width_mm']:.3f}mm",
            "height": f"{item['height_mm']:.3f}mm",
            "viewBox": panel_root.get("viewBox", f"0 0 {panel_w} {panel_h}"),
            "overflow": "visible",
        })
        for child in list(panel_root):
            nested.append(child)
        label = ET.SubElement(root, f"{{{SVG_NS}}}text", {
            "x": f"{item['x_mm']:.3f}",
            "y": f"{item['label_y_mm']:.3f}",
            "font-family": FONT_FAMILY,
            "font-size": f"{PANEL_LABEL_PT:.1f}pt",
            "font-weight": "bold",
            "fill": "#000000",
        })
        label.text = item["label"]
    out = ASSEMBLED_DIR / f"{name}.svg"
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def assemble_one(name, rows):
    canvas_h, placements = placements_for(rows)
    ASSEMBLED_DIR.mkdir(parents=True, exist_ok=True)
    assemble_pdf(name, canvas_h, placements)
    assemble_svg(name, canvas_h, placements)
    records = []
    for item in placements:
        records.append({
            "figure": name,
            "panel": item["panel"],
            "label": item["label"],
            "x_mm": round(item["x_mm"], 3),
            "y_top_mm": round(item["y_top_mm"], 3),
            "width_mm": item["width_mm"],
            "height_mm": item["height_mm"],
        })
    return canvas_h, records


def main():
    records = []
    for name, rows in LAYOUTS.items():
        height, placed = assemble_one(name, rows)
        records.extend(placed)
        print(name, f"{FIGURE_WIDTH_MM:.1f} x {height:.1f} mm")
    pd.DataFrame(records).to_csv(ASSEMBLED_DIR / "assembly_coordinates_mm.csv", index=False)
    for pdf in sorted(ASSEMBLED_DIR.glob("Figure*.pdf")) + sorted(ASSEMBLED_DIR.glob("SuppFigure*.pdf")):
        preview = ASSEMBLED_DIR / pdf.stem
        import subprocess
        subprocess.check_call(["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf), str(preview)])


if __name__ == "__main__":
    main()
