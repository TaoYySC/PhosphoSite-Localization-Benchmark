"""Repository integrity checks that do not run experimental analyses."""

from __future__ import annotations

import compileall
import importlib
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

CORE_MODULES = (
    "phosloc.notation",
    "phosloc.dataset_palette",
    "phosloc.models",
    "phosloc.paths",
    "phosloc.theoretical_core",
    "pipelines.figures.nm_config",
    "pipelines.figures.run_all",
    "pipelines.figures.plot_localization_benchmark",
    "pipelines.figures.plot_diagnostic_evidence",
    "pipelines.figures.plot_evidence_recovery",
    "pipelines.figures.plot_evidence_integration",
    "pipelines.figures.plot_external_evaluation",
    "pipelines.figures.assemble_figures",
    "pipelines.figures.qa_check",
)

REQUIRED_SCRIPTS = (
    "scripts/download_data/download.sh",
    "scripts/run_benchmark/run.sh",
    "scripts/run_prosit/run.sh",
    "scripts/run_expansion/run.sh",
    "scripts/run_evaluation/run.sh",
    "scripts/build_ascorepro.sh",
    "scripts/build_ptmprophet.sh",
    "pipelines/figures/run_all.py",
    "pipelines/prepare_data/assemble_localization_inputs.py",
    "pipelines/localization_benchmark/assemble_nine_method_tables.py",
    "pipelines/external_evaluation/u2os/summarize_native_rule_tpe.py",
    "manuscript/localization_benchmark/run.sh",
    "manuscript/diagnostic_evidence/run.sh",
    "manuscript/evidence_recovery/run.sh",
    "manuscript/evidence_integration/run.sh",
    "manuscript/external_evaluation/run.sh",
    "manuscript/supplementary_figures/run.sh",
    "examples/run_quickstart.py",
)

REQUIRED_DOCS = (
    "README.md",
    "docs/installation.md",
    "docs/reproducibility.md",
    "docs/methods.md",
    "docs/datasets.md",
    "docs/data_availability.md",
    "docs/diagnostic_evidence.md",
    "manuscript/README.md",
    "manuscript/localization_benchmark/README.md",
    "manuscript/diagnostic_evidence/README.md",
    "manuscript/evidence_recovery/README.md",
    "manuscript/evidence_integration/README.md",
    "manuscript/external_evaluation/README.md",
    "manuscript/supplementary_figures/README.md",
    "manuscript/supplementary_tables/README.md",
    "examples/README.md",
    "data/README.md",
)


def _prepare_import_path() -> None:
    for path in (str(ROOT), str(SRC)):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ["PHOSLOC_DATA"] = tempfile.mkdtemp(prefix="phosloc-import-")


class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _prepare_import_path()

    def test_python_syntax(self):
        self.assertTrue(compileall.compile_dir(str(ROOT / "src"), quiet=1))
        self.assertTrue(compileall.compile_dir(str(ROOT / "pipelines"), quiet=1))
        self.assertTrue(compileall.compile_dir(str(ROOT / "adapters"), quiet=1))
        self.assertTrue(compileall.compile_dir(str(ROOT / "scripts"), quiet=1))
        self.assertTrue(compileall.compile_dir(str(ROOT / "examples"), quiet=1))
        self.assertTrue(compileall.compile_dir(str(ROOT / "tests"), quiet=1))

    def test_module_imports(self):
        for name in CORE_MODULES:
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_config_files(self):
        yaml_files = sorted((ROOT / "configs").rglob("*.yaml"))
        self.assertTrue(yaml_files)
        for path in yaml_files:
            with self.subTest(path=str(path.relative_to(ROOT))):
                loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertIsInstance(loaded, dict)
        methods = yaml.safe_load((ROOT / "configs/methods/methods.yaml").read_text(encoding="utf-8"))
        self.assertEqual(len(methods["methods"]), 10)
        environment = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
        self.assertEqual(environment["name"], "phosloc")

    def test_script_and_document_paths(self):
        for relative in REQUIRED_SCRIPTS + REQUIRED_DOCS:
            path = ROOT / relative
            with self.subTest(path=relative):
                self.assertTrue(path.is_file(), relative)

    def test_internal_document_links(self):
        markdown_files = [ROOT / "README.md", ROOT / "CITATION.cff"]
        markdown_files.extend(sorted((ROOT / "docs").glob("*.md")))
        markdown_files.extend(sorted((ROOT / "manuscript").rglob("*.md")))
        markdown_files.extend(sorted((ROOT / "examples").glob("*.md")))
        markdown_files.append(ROOT / "data" / "README.md")
        missing = []
        for path in markdown_files:
            if path.suffix != ".md":
                continue
            text = path.read_text(encoding="utf-8")
            for target in LINK.findall(text):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                relative = target.split("#", 1)[0]
                if not relative:
                    continue
                resolved = (path.parent / relative).resolve()
                if not resolved.exists():
                    missing.append(f"{path.relative_to(ROOT)} -> {target}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
