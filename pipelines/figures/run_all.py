"""Redraw every source panel, assemble figures and write the QA report."""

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

import pipelines.figures.plot_figure1
import pipelines.figures.plot_figure2
import pipelines.figures.plot_figure3
import pipelines.figures.plot_figure4
import pipelines.figures.plot_figure5
import pipelines.figures.assemble_figures
import pipelines.figures.qa_check


def main():
    plot_figure1.main()
    plot_figure2.main()
    plot_figure3.main()
    plot_figure4.main()
    plot_figure5.main()
    assemble_figures.main()
    qa_check.main()


if __name__ == "__main__":
    main()
