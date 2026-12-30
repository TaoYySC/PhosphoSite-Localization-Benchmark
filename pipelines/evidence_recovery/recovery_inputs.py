"""Inputs for the Figure 3 replay with Figure 4 T/P/TP definitions.

T remains the theoretical expansion beyond StandardBY. P uses the union of
Figure 4 represented predicted-spectrum ions. A predictor contributes only when
it produced a complete prediction for every candidate of that PSM.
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
from phosloc.paths import CODE, DATA

from pathlib import Path
import os
import numpy as np
import pandas as pd

W = DATA / "Figure3_Figure4_TP_Definitions"
ROOT = DATA
RES = ROOT / "results"
ABL = RES / "manuscript_figures/main/figure3B_theoretical_fragment_ablation"
EXTENDED_COHORT = W / "inputs/cohort.parquet"
THEORY_DIRS = ["B2_2_high_charge", "B2_3_phosphate_NL", "B2_4_a_ions", "B2_5_water_NL", "B2_6_ammonia_NL"]
NODE_COLS = ["psm_id", "site", "mz", "cleavage", "token", "candidate_order", "represented"]


def read_pred(ids):
    ids = list(ids)
    out = pd.read_parquet(W / "inputs" / "figure4_p_nodes.parquet", columns=NODE_COLS,
                          filters=[("psm_id", "in", ids)])
    missing = set(ids) - set(out.psm_id)
    if missing:
        raise RuntimeError(f"{len(missing)} PSMs have no predicted-spectrum nodes")
    return out


def pred_by_site(frame, sites, candidate_order):
    assert frame.candidate_order.eq(candidate_order).all()
    nodes = {int(site): [] for site in sites}
    represented = frame.loc[frame.represented]
    for row in represented.itertuples(index=False):
        nodes[int(row.site)].append((float(row.mz), int(row.cleavage), str(row.token)))
    return nodes


def read_theory(ids):
    ids = list(ids)
    cols = ["psm_id", "candidate_id", "fragment_id", "mz", "series", "charge", "loss"]
    parts = []
    for folder in sorted(THEORY_DIRS):
        part = pd.read_parquet(ABL / folder / "fragment_level_changes.parquet", columns=cols,
                               filters=[("change", "==", "added"), ("psm_id", "in", ids)])
        parts.append(part)
    new = pd.read_parquet(W / "inputs/theory_added_new.parquet", columns=cols)
    parts.append(new[new.psm_id.isin(ids)])
    out = pd.concat(parts, ignore_index=True)
    out["candidate_id"] = out.candidate_id.astype(str)
    return out


def read_ledger(ids):
    cache = W / "inputs/ledger.parquet"
    if not cache.exists():
        keep = set(pd.read_parquet(EXTENDED_COHORT, columns=["psm_id"]).psm_id)
        chunks = []
        path = RES / "shared_failure_analysis/04_spectral_evidence/full/experimental_sdi_matches.tsv.gz"
        for chunk in pd.read_csv(path, sep="\t", chunksize=250000):
            chunks.append(chunk[chunk.psm_id.isin(keep) & chunk.ambiguity_status.eq("unique")])
        pd.concat(chunks, ignore_index=True).to_parquet(cache, index=False)
    out = pd.read_parquet(cache)
    return out[out.psm_id.isin(set(ids))].reset_index(drop=True)


def shard():
    value = os.environ.get("F3_SHARD")
    if not value:
        return None
    index, count = value.split("/")
    return int(index), int(count)


def shard_groups(cohort, columns=("dataset", "raw_file")):
    groups = list(cohort.groupby(list(columns), sort=False))
    current = shard()
    if current is None:
        return groups
    index, count = current
    sizes = sorted(range(len(groups)), key=lambda item: -len(groups[item][1]))
    load = [0] * count
    owner = {}
    for item in sizes:
        target = int(np.argmin(load))
        owner[item] = target
        load[target] += len(groups[item][1])
    return [group for item, group in enumerate(groups) if owner[item] == index]


def suffix():
    current = shard()
    return "" if current is None else f".shard{current[0]}"
