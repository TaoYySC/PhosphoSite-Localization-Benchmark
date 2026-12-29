#!/usr/bin/env python3
"""Export Figure 3 T additions and raw predicted-spectrum nodes for the strict cohort.

T uses the same theoretical variants as the adopted Figure 3 replay. P nodes are
generated separately for DeepMS2, pDeep3 and DeepFLR. A predictor contributes nodes
for a PSM only when every candidate has a complete prediction, matching Figure 3B
and the Figure 4 provider rule. Predicted intensity does not add coordinates.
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
OUT = ROOT / "results/unified_strict_accuracy/figure3/inputs"
MAIN = ROOT / "results/manuscript_figures/main"
F3B = MAIN / "Figure3B_Independent_Predicted_Spectrum_Information/v20261214_formal"
ABL = MAIN / "figure3B_theoretical_fragment_ablation"
sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.predictors import (  # noqa: E402
    DeepFLRLoader, DeepMS2Loader, candidate_decoration, decoration_to_pdeep3_modinfo,
    iter_native_fragments, oxidation_sites,
)
from phosloc.prediction_config import PDEEP3_CHANNELS, PDEEP3_LINES, PDEEP3_REL  # noqa: E402
from phosloc.information_core import layer_metrics, nearest  # noqa: E402
from phosloc.fragment_variants import variants, identity  # noqa: E402
from phosloc.theoretical_core import TheoreticalPeptide, fragment_ions, parse_positions  # noqa: E402

KEY = ["dataset", "psm_id"]
THEORY_DIRS = ["B2_2_high_charge", "B2_3_phosphate_NL", "B2_4_a_ions", "B2_5_water_NL", "B2_6_ammonia_NL"]
THEORY_VARIANTS = ["HighCharge_PTM", "Phosphate_ST", "AIons_PTM", "WaterNL_Andromeda", "AmmoniaNL_Andromeda"]
PREDICTORS = ["DeepMS2", "pDeep3", "DeepFLR"]


def load_mgf(dataset, raw, scans):
    run = Path(raw).stem
    folder = ROOT / "results" / dataset / "formal"
    index = pd.read_parquet(folder / "sdi/data/mgf_index" / f"{run}.parquet",
                            columns=["scan_number", "offset", "end_offset"]).set_index("scan_number")
    path = folder / "spectra" / run / f"{run}.mgf"
    with path.open("rb") as handle:
        for scan in scans:
            row = index.loc[scan]
            handle.seek(int(row.offset))
            lines = handle.read(int(row.end_offset - row.offset)).decode().splitlines()
            xy = np.array([tuple(map(float, line.split()[:2])) for line in lines if line and line[0] in "0123456789+-."])
            xy = xy[np.isfinite(xy).all(axis=1) & (xy > 0).all(axis=1)]
            x, ids = np.unique(xy[:, 0], return_inverse=True)
            y = np.zeros(len(x))
            np.add.at(y, ids, xy[:, 1])
            yield scan, x, y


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


def pdeep3_fragments(row, sites, index):
    rows = []
    sequence = str(row.peptide_sequence)
    charge = int(row.precursor_charge)
    for site in sites:
        decoration = candidate_decoration(sequence, site, oxidation_sites(row))
        key = f"{sequence}|{decoration_to_pdeep3_modinfo(sequence, decoration)}|{charge}"
        channels = index.get(key)
        if channels is None:
            return None
        rows.extend(iter_native_fragments(sequence, site, decoration, channels, PDEEP3_CHANNELS, "raw_model", True))
    return rows


def node_frame(row, sites, predictor, fragments, query):
    _, nodes = layer_metrics(fragments, sites, query, str(row.true_position))
    count = len(nodes["mz"])
    nearest_peak = nearest(nodes["mz"], query[:, 0])
    intensity = np.zeros(count)
    hit = nearest_peak >= 0
    intensity[hit] = query[nearest_peak[hit], 1]
    return pd.DataFrame(dict(
        dataset=row.dataset, psm_id=row.psm_id, predictor=predictor, layer="raw", mz=nodes["mz"],
        potential_candidate_mask=nodes["pm"], resolution_candidate_mask=nodes["rm"], represented=nodes["support"],
        candidate_order=[";".join(sites)] * count, candidate_intensities=list(nodes["iv"]),
        nearest_query_peak_id=nearest_peak, nearest_experimental_intensity=intensity))


def theory_added(cohort):
    rows = []
    for row in cohort.itertuples():
        sites = parse_positions(row.candidate_sites)
        mods = tuple((int(item["position"]), float(item["delta_mass"]), item["name"])
                     for item in json.loads(row.other_modifications))
        peptide = TheoreticalPeptide(row.peptide_sequence, sites, int(row.phosphate_count),
                                     int(row.precursor_charge), row.fragmentation_mode, mods)
        ladder = {str(site): [dict(Series=ion["ion_series"], Ordinal=ion["ion_number"],
                                   Charge=ion["fragment_charge"], Loss="", Mz=ion["theoretical_mz"])
                              for ion in fragment_ions(peptide, (site,))] for site in sites}
        payload = dict(sequence=row.peptide_sequence, charge=int(row.precursor_charge), sites=ladder)
        for site in ladder:
            variants_for_site = variants(payload, site, ["StandardBY"] + THEORY_VARIANTS)
            baseline = {identity(ion) for ion in variants_for_site["StandardBY"]}
            for name in THEORY_VARIANTS:
                for ion in variants_for_site[name]:
                    if identity(ion) not in baseline:
                        rows.append(dict(
                            psm_id=row.psm_id, candidate_id=str(site),
                            fragment_id=f"{ion['Series']}{ion['Ordinal']}^{ion['Charge']}:{ion['Loss']}",
                            mz=ion["Mz"], series=ion["Series"], charge=ion["Charge"], loss=ion["Loss"],
                            variant=name))
    return pd.DataFrame(rows)


def archived_theory_ids():
    ids = set()
    for folder in THEORY_DIRS:
        part = pd.read_parquet(ABL / folder / "fragment_level_changes.parquet", columns=["psm_id", "change"])
        ids |= set(part.loc[part.change.eq("added"), "psm_id"])
    return ids


def load_cohort():
    cohort = pd.read_parquet(OUT / "cohort.parquet")
    stage3 = pd.read_csv(
        ROOT / "results/shared_failure_analysis/03_theoretical_features/theoretical_psm_features.tsv",
        sep="\t", low_memory=False)
    stage4 = pd.read_csv(
        ROOT / "results/shared_failure_analysis/04_spectral_evidence/full/experimental_psm_features.tsv",
        sep="\t", usecols=["psm_id", "raw_file", "scan_number"])
    frame = cohort[KEY + ["true_position"]].merge(stage3, on=KEY, validate="1:1").merge(stage4, on="psm_id", validate="1:1")
    assert len(frame) == len(cohort)
    return frame


def fragments_for(predictor, row, sites, loaders, pdeep3):
    if predictor == "DeepFLR":
        return loaders["DeepFLR"].fragments_for_psm(row.psm_id, sites)
    if predictor == "DeepMS2":
        return loaders["DeepMS2"].fragments_for_psm(row, sites)
    return pdeep3_fragments(row, sites, pdeep3)


def export_nodes(cohort):
    coverage = []
    written = {name: [] for name in PREDICTORS}
    for dataset, group in cohort.groupby("dataset", sort=False):
        loaders = {"DeepFLR": DeepFLRLoader(dataset), "DeepMS2": DeepMS2Loader(dataset)}
        wanted = set()
        for row in group.itertuples():
            for site in str(row.candidate_sites).split(";"):
                decoration = candidate_decoration(str(row.peptide_sequence), site, oxidation_sites(row))
                wanted.add(f"{row.peptide_sequence}|{decoration_to_pdeep3_modinfo(str(row.peptide_sequence), decoration)}|{int(row.precursor_charge)}")
        pdeep3 = read_pdeep3(dataset, wanted)
        print(dataset, "pDeep3 keys", len(wanted), "found", len(pdeep3), flush=True)
        for raw, sub in group.groupby("raw_file", sort=False):
            rows = {int(item.scan_number): item for item in sub.itertuples()}
            for scan, x, y in load_mgf(dataset, raw, rows):
                row = rows[scan]
                sites = str(row.candidate_sites).split(";")
                query = np.column_stack([x, y])
                record = dict(dataset=dataset, psm_id=row.psm_id)
                for predictor in PREDICTORS:
                    try:
                        fragments = fragments_for(predictor, row, sites, loaders, pdeep3)
                    except (ValueError, KeyError) as exc:
                        fragments = None
                        record[predictor] = f"invalid:{exc}"
                    else:
                        record[predictor] = bool(fragments)
                    if fragments:
                        written[predictor].append(node_frame(row, sites, predictor, fragments, query))
                coverage.append(record)
            print(dataset, raw, len(sub), flush=True)
    for predictor, frames in written.items():
        nodes = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        nodes.to_parquet(OUT / f"{predictor}_raw_nodes.parquet", index=False)
        print(predictor, "node rows", len(nodes), "psms", nodes.psm_id.nunique() if len(nodes) else 0, flush=True)
    audit = pd.DataFrame(coverage)
    audit.to_csv(OUT / "prediction_coverage.tsv", sep="\t", index=False)
    print(audit[PREDICTORS].mean().to_dict(), flush=True)
    return audit


def validate_pdeep3(cohort):
    archived = pd.read_parquet(
        F3B / "evidence_exports/pDeep3_native_and_enhanced_mass_nodes.parquet",
        columns=["psm_id", "mz", "candidate_order", "potential_candidate_mask", "represented"],
        filters=[("layer", "==", "raw")])
    sample_ids = sorted(set(cohort.psm_id) & set(archived.psm_id))
    sample_ids = sample_ids[:: max(1, len(sample_ids) // 40)][:40]
    sample = cohort[cohort.psm_id.isin(sample_ids)]
    generated = []
    for dataset, group in sample.groupby("dataset", sort=False):
        wanted = set()
        for row in group.itertuples():
            for site in str(row.candidate_sites).split(";"):
                decoration = candidate_decoration(str(row.peptide_sequence), site, oxidation_sites(row))
                wanted.add(f"{row.peptide_sequence}|{decoration_to_pdeep3_modinfo(str(row.peptide_sequence), decoration)}|{int(row.precursor_charge)}")
        index = read_pdeep3(dataset, wanted)
        for raw, sub in group.groupby("raw_file", sort=False):
            rows = {int(item.scan_number): item for item in sub.itertuples()}
            for scan, x, y in load_mgf(dataset, raw, rows):
                row = rows[scan]
                sites = str(row.candidate_sites).split(";")
                fragments = pdeep3_fragments(row, sites, index)
                assert fragments, row.psm_id
                generated.append(node_frame(row, sites, "pDeep3", fragments, np.column_stack([x, y])))
    mine = pd.concat(generated, ignore_index=True)
    checked = 0
    for pid, frame in mine.groupby("psm_id"):
        reference = archived[archived.psm_id.eq(pid)].sort_values("mz", kind="stable")
        frame = frame.sort_values("mz", kind="stable")
        assert len(reference) == len(frame), pid
        assert np.array_equal(reference.mz.to_numpy(), frame.mz.to_numpy()), pid
        assert np.array_equal(reference.potential_candidate_mask.to_numpy(), frame.potential_candidate_mask.to_numpy()), pid
        assert np.array_equal(reference.represented.to_numpy(), frame.represented.to_numpy()), pid
        checked += 1
    print("pDeep3 regeneration matched archive for", checked, "PSMs", flush=True)
    return checked


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort()
    checked = validate_pdeep3(cohort)
    covered = archived_theory_ids()
    missing = cohort.loc[~cohort.psm_id.isin(covered)].copy()
    print("theory to regenerate", len(missing), flush=True)
    theory = theory_added(missing) if len(missing) else pd.DataFrame(
        columns=["psm_id", "candidate_id", "fragment_id", "mz", "series", "charge", "loss", "variant"])
    theory.to_parquet(OUT / "theory_added_new.parquet", index=False)
    previous = ROOT / "Figure3_Prosit_Workspace/inputs/theory_added_new.parquet"
    if previous.exists() and len(theory):
        old = pd.read_parquet(previous)
        overlap = sorted(set(old.psm_id) & set(theory.psm_id))
        if overlap:
            left = old[old.psm_id.isin(overlap)].set_index(["psm_id", "candidate_id", "fragment_id"]).mz
            right = theory[theory.psm_id.isin(overlap)].set_index(["psm_id", "candidate_id", "fragment_id"]).mz
            assert left.index.is_unique and right.index.is_unique and set(left.index) == set(right.index)
            delta = float((left - right.loc[left.index]).abs().max())
            assert delta < 2e-5, delta
            print("regenerated theory matches previous new-PSM export", len(overlap), "max dmz", delta, flush=True)
    audit = export_nodes(cohort)
    summary = dict(
        validated_pdeep3_psms=checked,
        theory_regenerated_psms=int(missing.psm_id.nunique()),
        theory_rows=int(len(theory)),
        coverage=audit[PREDICTORS].mean().astype(float).to_dict(),
        coverage_by_dataset=audit.groupby("dataset")[PREDICTORS].mean().astype(float).reset_index().to_dict(orient="records"),
    )
    (OUT / "export_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
