from __future__ import annotations

import os
from pathlib import Path


def find_code(start: Path | None = None) -> Path:
    here = Path(start or __file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "src" / "phosloc").is_dir() and (parent / "adapters").is_dir() and (parent / "pipelines").is_dir():
            return parent
    raise RuntimeError("CODE root not found")


def _looks_like_data(path: Path) -> bool:
    return path.is_dir() and (path / "results").is_dir() and (
        (path / "tools").is_dir() or (path / "Figure1_Individual_Plots").is_dir()
    )


def find_data(code: Path | None = None) -> Path:
    env = os.environ.get("PHOSLOC_DATA", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    code = Path(code or CODE).resolve()
    candidates = [code.parent]
    if code.parent.is_dir():
        candidates.extend(sorted(path for path in code.parent.iterdir() if path.is_dir()))
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved != code and _looks_like_data(resolved):
            return resolved
    raise RuntimeError("Set PHOSLOC_DATA to the data project root")


CODE = find_code()
DATA = find_data(CODE)
