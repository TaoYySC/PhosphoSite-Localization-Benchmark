"""Load per-dataset YAML configs for synthetic DDA preprocess."""

from __future__ import annotations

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
from typing import Any

import yaml

from pipelines.prepare_data.synthetic_dda import EIGHT_DATASETS

ROOT = DATA
DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


def load_dataset(accession: str, root: Path | None = None) -> dict[str, Any]:
    accession = accession.upper()
    path = DATASETS_DIR / f"{accession}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset config: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config for {accession}")
    cfg["accession"] = accession
    cfg["_config_path"] = str(path)
    cfg["_root"] = str((root or ROOT).resolve())
    return cfg


def load_all(root: Path | None = None) -> dict[str, dict[str, Any]]:
    return {acc: load_dataset(acc, root=root) for acc in EIGHT_DATASETS}


def resolve_path(cfg: dict[str, Any], relative: str | Path) -> Path:
    root = Path(cfg["_root"])
    path = Path(relative)
    if path.is_absolute():
        return path
    return root / path
