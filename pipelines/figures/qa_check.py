"""Measure panel sizes, fonts, displayed numbers and alignment."""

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
import re
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

from pipelines.figures.nm_config import (
    ASSEMBLED_DIR, PANEL_DIR, PANEL_SIZE_MM, REPORT_DIR, SOURCE_PANELS,
)

TOKEN = re.compile(r"[+\-−]?\d[\d,]*(?:\.\d+)?%?")
ALLOWED_PT = {5.0, 5.5, 6.0, 6.5, 7.0, 8.0}
SAME_TYPE = [
    ("Figure2B", "Figure2C"),
    ("Figure3C", "Figure3D"),
    ("SuppFigure2A", "SuppFigure2B"),
    ("SuppFigure3A", "SuppFigure3B"),
    ("SuppFigure1D", "SuppFigure1E"),
    ("Figure2D", "Figure2E"),
]


def pdf_size_mm(path):
    text = subprocess.check_output(["pdfinfo", str(path)], text=True)
    for line in text.splitlines():
        if line.startswith("Page size"):
            parts = line.split()
            return float(parts[2]) * 25.4 / 72.0, float(parts[4]) * 25.4 / 72.0
    raise RuntimeError(path)


def pdf_fonts(path):
    text = subprocess.check_output(["pdffonts", str(path)], text=True, stderr=subprocess.STDOUT)
    names = []
    for line in text.splitlines()[2:]:
        if line.strip():
            names.append(line.split()[0])
    return names


def pdf_text(path):
    return subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True, stderr=subprocess.DEVNULL)


def tokens(text):
    return TOKEN.findall(text.replace("−", "-"))


def svg_text(path):
    root = ET.parse(path).getroot()
    parts = []
    for node in root.iter():
        if node.tag.endswith("text"):
            if node.text:
                parts.append(node.text)
            for child in node:
                if child.text:
                    parts.append(child.text)
                if child.tail:
                    parts.append(child.tail)
    return " ".join(parts)


def pdf_font_sizes(path):
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    sizes = []
    pattern = re.compile(rb"/F\d+\s+([0-9.]+)\s+Tf")
    for page in reader.pages:
        contents = page.get_contents()
        if contents is None:
            continue
        data = contents.get_data()
        sizes.extend(float(match) for match in pattern.findall(data))
    return sizes


def load_geometry(stem):
    path = PANEL_DIR / f"{stem}.geometry.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    number_rows = []
    font_rows = []
    for stem, (width, height) in PANEL_SIZE_MM.items():
        pdf = PANEL_DIR / f"{stem}.pdf"
        svg = PANEL_DIR / f"{stem}.svg"
        source = SOURCE_PANELS / f"{stem}.pdf"
        measured_w, measured_h = pdf_size_mm(pdf)
        fonts = pdf_fonts(pdf)
        arial = all("Arial" in name or "arial" in name.lower() for name in fonts) if fonts else False
        sizes = pdf_font_sizes(pdf)
        unexpected = sorted({round(size, 2) for size in sizes if round(size, 2) not in ALLOWED_PT and size + 1e-6 >= 5})
        below = sorted({round(size, 2) for size in sizes if size + 1e-6 < 5})
        source_tokens = tokens(pdf_text(source)) if source.exists() else []
        drawn_text = pdf_text(pdf)
        if svg.exists():
            drawn_text += "\n" + svg_text(svg)
        drawn_tokens = tokens(drawn_text)
        missing = [token for token in source_tokens if token not in drawn_tokens]
        missing_values = [token for token in missing if any(mark in token for mark in ".%+") or token.startswith("-")]
        rows.append({
            "panel": stem,
            "target_width_mm": width,
            "target_height_mm": height,
            "pdf_width_mm": round(measured_w, 3),
            "pdf_height_mm": round(measured_h, 3),
            "width_error_mm": round(abs(measured_w - width), 3),
            "height_error_mm": round(abs(measured_h - height), 3),
            "size_ok": abs(measured_w - width) <= 0.1 and abs(measured_h - height) <= 0.1,
            "pdf_exists": pdf.exists(),
            "svg_exists": svg.exists(),
            "fonts": ";".join(fonts),
            "arial_embedded": arial,
            "source_number_tokens": len(source_tokens),
            "redrawn_number_tokens": len(drawn_tokens),
            "missing_source_tokens": len(missing),
            "missing_value_tokens": len(missing_values),
        })
        number_rows.append({
            "panel": stem,
            "missing_tokens": " ".join(missing[:40]),
            "missing_count": len(missing),
            "missing_value_tokens": " ".join(missing_values[:40]),
            "missing_value_count": len(missing_values),
        })
        font_rows.append({
            "panel": stem,
            "sizes_pt": " ".join(f"{size:.2f}" for size in sorted(set(round(s, 2) for s in sizes))),
            "below_5pt": " ".join(f"{size:.2f}" for size in below),
            "unexpected_pt": " ".join(f"{size:.2f}" for size in unexpected),
            "font_ok": not below and not unexpected,
        })
    size = pd.DataFrame(rows)
    numbers = pd.DataFrame(number_rows)
    fonts = pd.DataFrame(font_rows)
    size.to_csv(REPORT_DIR / "panel_size_font_check.csv", index=False)
    numbers.to_csv(REPORT_DIR / "panel_number_check.csv", index=False)
    fonts.to_csv(REPORT_DIR / "panel_fontsize_check.csv", index=False)

    assembled = []
    for pdf in sorted(ASSEMBLED_DIR.glob("*.pdf")):
        if pdf.name.startswith("."):
            continue
        w, h = pdf_size_mm(pdf)
        assembled.append({
            "figure": pdf.stem,
            "width_mm": round(w, 3),
            "height_mm": round(h, 3),
            "width_ok": abs(w - 180.0) <= 0.1,
            "fonts": ";".join(pdf_fonts(pdf)),
        })
    assembled_df = pd.DataFrame(assembled)
    assembled_df.to_csv(REPORT_DIR / "assembled_size_check.csv", index=False)

    align = []
    for a, b in SAME_TYPE:
        ga, gb = load_geometry(a), load_geometry(b)
        wa, ha = pdf_size_mm(PANEL_DIR / f"{a}.pdf")
        wb, hb = pdf_size_mm(PANEL_DIR / f"{b}.pdf")
        axes_a = ga["axes"]
        axes_b = gb["axes"]
        n = min(len(axes_a), len(axes_b))
        max_delta = 0.0
        for index in range(n):
            for key in ("left_mm", "bottom_mm", "width_mm", "height_mm"):
                max_delta = max(max_delta, abs(axes_a[index][key] - axes_b[index][key]))
        align.append({
            "panel_a": a,
            "panel_b": b,
            "width_delta_mm": round(abs(wa - wb), 3),
            "height_delta_mm": round(abs(ha - hb), 3),
            "axes_delta_mm": round(max_delta, 3),
            "aligned": abs(wa - wb) <= 0.2 and abs(ha - hb) <= 0.2 and max_delta <= 0.2,
        })
    align_df = pd.DataFrame(align)
    align_df.to_csv(REPORT_DIR / "alignment_check.csv", index=False)

    lines = [
        "# Nature Methods style figure size and alignment report",
        "",
        f"Panels checked: {len(size)}",
        f"Panel size failures (>0.1 mm): {int((~size.size_ok).sum())}",
        f"Panels without embedded Arial: {int((~size.arial_embedded).sum())}",
        f"Panels with font sizes outside the specified set or below 5 pt: {int((~fonts.font_ok).sum())}",
        f"Panels with missing source numeric tokens: {int((numbers.missing_count > 0).sum())}",
        f"Panels with missing signed or decimal value tokens: {int((numbers.missing_value_count > 0).sum())}",
        f"Same-type alignment failures (>0.2 mm): {int((~align_df.aligned).sum())}",
        f"Assembled figures with width error >0.1 mm: {int((~assembled_df.width_ok).sum()) if len(assembled_df) else 'NA'}",
        "",
        "## Panel sizes",
        size.to_string(index=False),
        "",
        "## Font sizes",
        fonts.to_string(index=False),
        "",
        "## Numeric token comparison against source PDFs",
        numbers.to_string(index=False),
        "",
        "## Same-type alignment",
        align_df.to_string(index=False),
        "",
        "## Assembled figures",
        assembled_df.to_string(index=False) if len(assembled_df) else "none",
        "",
        "Notes:",
        "- Source folder Figure1_Individual_Plots/unified_figure4_tp_definitions was not modified.",
        "- Numeric comparison uses PDF text tokens. Layout reflow can split tokens; inspect missing_tokens before treating a count as a data change.",
        "- Panel letters are lowercase and placed on assembled figures only.",
        "- Assembled PDF and SVG place each panel at 100% of its drawn millimetre size.",
        "- Figure 1A, Figure 3A and Figure 3F/G spectra are not present as files in the source panel folder; assembled Figure 1/3 therefore contain the redrawn quantitative panels from that folder.",
        "- Same-type axes positions are taken from the millimetre axes rectangles recorded at export.",
        "- SuppFigure3C log ticks are drawn as Arial 10 plus a 5 pt exponent, because mathtext superscripts fell to 4.2 pt and the embedded Arial files lack Unicode superscript glyphs.",
        "- SuppFigure1D and SuppFigure1E colorbar ticks restore the source sequence -40 to 40 in steps of 10.",
        "- SuppFigure2D is drawn at the two-column width of 86 mm so the Supplementary Figure 2 row fills 176 mm and the y-axis title no longer overlaps the tick labels.",
        "- Rotated dataset identifiers can be split by pdftotext. SVG text is included in the numeric comparison. Tokens without a sign, decimal or percent sign are treated as extraction fragments unless a signed or decimal value is also missing.",
    ]
    (REPORT_DIR / "size_alignment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_DIR / "size_alignment_report.md")
    print(size[["panel", "width_error_mm", "height_error_mm", "size_ok", "arial_embedded", "missing_source_tokens"]].to_string(index=False))
    print(fonts.loc[~fonts.font_ok, ["panel", "sizes_pt", "below_5pt", "unexpected_pt"]].to_string(index=False))


if __name__ == "__main__":
    main()
