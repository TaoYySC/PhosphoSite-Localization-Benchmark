#!/usr/bin/env python3
"""Export Figure 3 P coordinates using the Figure 4 predicted-spectrum definition.

A predictor contributes a PSM only when every candidate has a complete native
prediction. pDeep3 and DeepFLR ions are represented when predicted intensity is
greater than zero. DeepMS2 ions are represented when raw, joint, or support
intensity is greater than zero, matching the Figure 4 MP peak rule. Predicted
intensity selects coordinates only; Figure 3 still scores experimental intensity.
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

import json
import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

ROOT = DATA
OUT = ROOT / "results/unified_figure4_tp_definitions/figure3/inputs"
MAIN = ROOT / "results/manuscript_figures/main"
F3B = MAIN / "Figure3B_Independent_Predicted_Spectrum_Information/v20261214_formal"
sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.features_p import load_kernel  # noqa: E402
from phosloc.predictors import DeepFLRLoader, DeepMS2Loader  # noqa: E402
from phosloc.prediction_config import PDEEP3_LINES, PDEEP3_REL  # noqa: E402

PREDICTORS = {"DeepMS2": "ms", "pDeep3": "p3", "DeepFLR": "flr"}


def figure4_ox(row):
    return ";".join(str(item["position"]) for item in json.loads(row.other_modifications))


def read_pdeep3(dataset, wanted):
    path = ROOT / PDEEP3_REL.format(dataset=dataset)
    index, channels, title = {}, {}, None
    with path.open("r", encoding="ascii", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                channels, title = {}, None
                continue
            if line == "END IONS":
                if title and title in wanted:
                    index[title] = dict(channels)
                continue
            if line.startswith("TITLE="):
                title = line.split("=", 1)[1]
                continue
            if "=" not in line:
                continue
            name, values = line.split("=", 1)
            if name not in PDEEP3_LINES:
                continue
            channel = PDEEP3_LINES[name]
            parsed = [0.0 if (not token.strip() or token.strip() == "-0.0") else max(0.0, float(token))
                      for token in values.split(",")]
            channels[channel] = parsed[::-1] if channel.startswith("y") else parsed
    return index


def complete(raw, keys, length):
    if raw is None:
        return False
    return all(channel in raw and len(raw[channel]) >= length - 1 for channel in keys)


def represented_mask(kind, values):
    if kind == "ms":
        return (values[:, 0] > 0) | (values[:, 3] > 0) | (values[:, 4] > 0)
    return values[:, 0] > 0


def raw_for(kind, row, site, ox, kernel, loaders, pdeep3):
    sequence = str(row.peptide_sequence)
    charge = int(row.precursor_charge)
    decoration = kernel["candidate_decoration"](sequence, site, ox)
    if kind == "ms":
        modification = kernel["decoration_to_deepms2_modification"](sequence, decoration)
        record = loaders["DeepMS2"].index.get((sequence, modification, charge))
        return None if record is None else record["ions"]
    if kind == "p3":
        key = f"{sequence}|{kernel['decoration_to_pdeep3_modinfo'](sequence, decoration)}|{charge}"
        return pdeep3.get(key)
    group = loaders["DeepFLR"].by_psm.get(row.psm_id)
    if group is None:
        return None
    match = group[group.candidate_sites.astype(str).eq(str(site))]
    if match.empty:
        return None
    matrix = np.asarray(loaders["DeepFLR"].predictions[int(match.index[0])], dtype=np.float32)
    matrix = np.exp2(matrix) - 1
    return kernel["deepflr_matrix_to_ion_number_vectors"](matrix)


def nodes_for_candidate(kind, predictor, sequence, site, ox, raw, kernel):
    masses, channels, indexes, values, _, _ = kernel["build"](sequence, site, ox, raw, kind)
    keep = represented_mask(kind, values)
    rows = []
    parse_channel = kernel["parse_channel"]
    for mz, channel, index in zip(masses[keep], channels[keep], indexes[keep]):
        meta = parse_channel(str(channel))
        ion_number = int(index) + 1
        cut = ion_number if meta["ion_type"] == "b" else len(sequence) - ion_number
        rows.append((float(mz), cut, f"{predictor}:{channel}:{ion_number}", int(site)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kernel = load_kernel()
    keys = {"ms": kernel["ms"], "p3": kernel["pd3"], "flr": list(kernel["ION_SCHEMA"])}
    cohort = pd.read_parquet(OUT / "cohort.parquet")
    stage3 = pd.read_csv(
        ROOT / "results/shared_failure_analysis/03_theoretical_features/theoretical_psm_features.tsv",
        sep="\t", low_memory=False)
    frame = cohort[["dataset", "psm_id"]].merge(stage3, on=["dataset", "psm_id"], validate="1:1")
    assert len(frame) == len(cohort)
    rows = []
    coverage = []
    for dataset, group in frame.groupby("dataset", sort=False):
        loaders = {"DeepFLR": DeepFLRLoader(dataset), "DeepMS2": DeepMS2Loader(dataset)}
        wanted = set()
        for row in group.itertuples():
            ox = figure4_ox(row)
            for site in str(row.candidate_sites).split(";"):
                decoration = kernel["candidate_decoration"](str(row.peptide_sequence), site, ox)
                wanted.add(
                    f"{row.peptide_sequence}|{kernel['decoration_to_pdeep3_modinfo'](str(row.peptide_sequence), decoration)}|{int(row.precursor_charge)}"
                )
        pdeep3 = read_pdeep3(dataset, wanted)
        print(dataset, "pDeep3 keys", len(wanted), "found", len(pdeep3), flush=True)
        for index, row in enumerate(group.itertuples(), start=1):
            sites = str(row.candidate_sites).split(";")
            ox = figure4_ox(row)
            sequence = str(row.peptide_sequence)
            record = {"dataset": dataset, "psm_id": row.psm_id}
            psm_rows = []
            for predictor, kind in PREDICTORS.items():
                raws = [raw_for(kind, row, site, ox, kernel, loaders, pdeep3) for site in sites]
                ok = all(complete(raw, keys[kind], len(sequence)) for raw in raws)
                record[predictor] = ok
                if not ok:
                    continue
                for site, raw in zip(sites, raws):
                    psm_rows.extend(
                        (row.psm_id, site_id, mz, cut, token, row.candidate_sites, True)
                        for mz, cut, token, site_id in nodes_for_candidate(
                            kind, predictor, sequence, site, ox, raw, kernel)
                    )
            if not psm_rows:
                psm_rows.append((row.psm_id, int(sites[0]), np.nan, 0, "", row.candidate_sites, False))
            rows.extend(psm_rows)
            coverage.append(record)
            if index % 1000 == 0:
                print(dataset, index, "/", len(group), flush=True)
        print(dataset, "done", len(group), flush=True)
    nodes = pd.DataFrame(rows, columns=["psm_id", "site", "mz", "cleavage", "token", "candidate_order", "represented"])
    nodes.to_parquet(OUT / "figure4_p_nodes.parquet", index=False)
    audit = pd.DataFrame(coverage)
    audit.to_csv(OUT / "prediction_coverage.tsv", sep="\t", index=False)
    summary = {
        "psms": int(audit.psm_id.nunique()),
        "represented_rows": int(nodes.represented.sum()),
        "coverage": audit[list(PREDICTORS)].mean().astype(float).to_dict(),
        "coverage_by_dataset": audit.groupby("dataset")[list(PREDICTORS)].mean().astype(float).reset_index().to_dict(orient="records"),
        "definition": {
            "T": "Figure 4 theoretical families beyond the Figure 3 StandardBY baseline: charge, phosphate, a, water, ammonia. Ladder ions remain in Baseline.",
            "P": "Union of Figure 4 represented predicted ions from DeepMS2, pDeep3 and DeepFLR.",
            "TP": "Coordinate union of T and P.",
            "DeepMS2_represented": "raw, joint or support intensity > 0",
            "pDeep3_DeepFLR_represented": "predicted intensity > 0",
        },
    }
    (OUT / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
