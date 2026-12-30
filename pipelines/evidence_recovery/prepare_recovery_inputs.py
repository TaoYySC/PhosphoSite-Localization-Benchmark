#!/usr/bin/env python3
"""Stage Figure 3 replay inputs next to the recovery workspace."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import DATA

import pandas as pd

ROOT = DATA
STRICT = ROOT / "results/unified_strict_accuracy/figure3/inputs"
PLOT = ROOT / "results/unified_figure4_tp_definitions/figure3/inputs"
MATCHES = ROOT / "results/shared_failure_analysis/04_spectral_evidence/full/experimental_sdi_matches.tsv.gz"


def copy_if_needed(source: Path, target: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)


def main() -> None:
    PLOT.mkdir(parents=True, exist_ok=True)
    copy_if_needed(STRICT / "cohort.parquet", PLOT / "cohort.parquet")
    copy_if_needed(STRICT / "theory_added_new.parquet", PLOT / "theory_added_new.parquet")
    cohort = pd.read_parquet(PLOT / "cohort.parquet", columns=["psm_id"])
    keep = set(cohort.psm_id)
    chunks = []
    for chunk in pd.read_csv(MATCHES, sep="\t", chunksize=250000):
        chunks.append(chunk[chunk.psm_id.isin(keep) & chunk.ambiguity_status.eq("unique")])
    ledger = pd.concat(chunks, ignore_index=True)
    ledger.to_parquet(PLOT / "ledger.parquet", index=False)
    print("staged recovery inputs", PLOT, "ledger_psms", int(ledger.psm_id.nunique()), flush=True)


if __name__ == "__main__":
    main()
