"""Shared contracts for the isolated verification revision."""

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

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from pipelines.run_localizers.audit_campaign import ROOT, CAMPAIGN, DATASETS, METHODS, freeze_for, read_tsv, atomic_text

BASE = ROOT / "results/nine_method_benchmark/verification_v1"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=columns)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False, sep="\t" if path.suffix == ".tsv" else ",", na_rep="NA")
    return frame


def js(path, value):
    atomic_text(path, json.dumps(value, indent=2, default=str) + "\n")


def package(ds):
    return ROOT / f"results/{ds}/benchmark_inputs" / ("published_comet_lda" if ds == "PXD031171" else "msfragger_primary")


def physical_key(row):
    return row.get("raw_file"), str(row.get("scan_number") or row.get("native_scan")), str(row.get("charge")), row.get("peptide_sequence")


def positions(value):
    return tuple(sorted(int(x) for x in str(value or "").split(";") if x))


def fixed_mods(psm, manifest=None):
    """Canonical explicit non-phospho chemistry; do not infer absent heavy labels."""
    mods = []
    if manifest is not None:
        for m in json.loads(manifest.get("other_modifications") or "[]"):
            mods.append((int(m.get("position") or m.get("position_1based") or 0),
                round(float(m.get("mass_delta") or m.get("delta_mass") or m.get("mass") or 0), 4)))
    return sorted(set(mods))
