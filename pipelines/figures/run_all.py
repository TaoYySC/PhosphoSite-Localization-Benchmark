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

import pipelines.figures.plot_localization_benchmark
import pipelines.figures.plot_diagnostic_evidence
import pipelines.figures.plot_evidence_recovery
import pipelines.figures.plot_evidence_integration
import pipelines.figures.plot_external_evaluation
import pipelines.figures.assemble_figures
import pipelines.figures.qa_check


def main():
    plot_localization_benchmark.main()
    plot_diagnostic_evidence.main()
    plot_evidence_recovery.main()
    plot_evidence_integration.main()
    plot_external_evaluation.main()
    assemble_figures.main()
    qa_check.main()


if __name__ == "__main__":
    main()
