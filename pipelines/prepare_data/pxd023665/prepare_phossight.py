"""Prepare PhosSight candidate components, not a fabricated rescoring PIN."""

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

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from pipelines.prepare_data.benchmark_inputs.materialize_tool_inputs import STATUS_FIELDS
from pipelines.prepare_data.benchmark_inputs.prepare_common import parse_positions, write_tsv
from adapters.phossight.paper_native_workflow import (
    PDEEP_MODEL, encode_sequence, rewrite_mgf, sha256, title_for,
)
from pipelines.prepare_data.pxd023665.preprocess import OUTPUT, ROOT, read_tsv, save_json


DEFAULT_PACKAGE = ROOT / "results/PXD023665/benchmark_inputs/published_maxquant_candidates"
MAPPING_FIELDS = [
    "candidate_id", "spectrum_id", "candidate_sites", "peptide_sequence", "charge",
    "run_id", "native_scan", "retention_time_min", "isoform_sequence",
    "pdeep_modinfo", "title",
]
AUDIT_FIELDS = [
    "psm_id", "spectrum_id", "run_id", "scan_number", "sequence", "modified_sequence",
    "charge", "precursor_mz", "retention_time", "search_score", "delta_score", "pep",
    "psm_qvalue", "target_decoy", "contaminant", "rank", "proteins", "mass_error_da",
    "matched_peaks", "intensity_coverage", "peak_coverage", "parse_error",
]


def encode_candidates(psms, candidates, run_id):
    by_id = {row["benchmark_psm_id"]: row for row in psms}
    if len(by_id) != len(psms) or len({r["spectrum_id"] for r in psms}) != len(psms):
        raise ValueError("duplicate PhosSight PSM or spectrum")
    rows, detectability, counts, seen = [], [], Counter(), set()
    for candidate in candidates:
        psm = by_id[candidate["benchmark_psm_id"]]
        sequence = psm["peptide_sequence"]
        sites = parse_positions(candidate["candidate_sites"])
        if (len(sites) != 1 or int(psm["n_phospho"]) != 1
                or int(candidate["n_phospho"]) != 1
                or not 1 <= sites[0] <= len(sequence)
                or sequence[sites[0]-1] not in "STY"
                or sites[0] not in parse_positions(psm["candidate_sites"])):
            raise ValueError("invalid single-phosphorylation candidate")
        if (candidate["spectrum_id"] != psm["spectrum_id"]
                or candidate["peptide_sequence"] != sequence
                or candidate["other_modifications"] != psm["other_modifications"]
                or int(candidate["charge"]) != int(psm["charge"])):
            raise ValueError("candidate/PSM mapping differs")
        if "C" in sequence or not 7 <= len(sequence) <= 30 or not 2 <= int(psm["charge"]) <= 6:
            raise ValueError("candidate is outside the common chemistry cohort")
        key = (psm["benchmark_psm_id"], sites)
        if candidate["candidate_id"] in seen or counts[key]:
            raise ValueError("duplicate candidate ID or phosphosite")
        seen.add(candidate["candidate_id"])
        counts[key] += 1
        mods = [(sites[0], f"Phospho[{sequence[sites[0]-1]}]")]
        for mod in json.loads(psm["other_modifications"]):
            position = int(mod["position"])
            if (mod["name"] != "Oxidation" or not 1 <= position <= len(sequence)
                    or sequence[position-1] != "M"):
                raise ValueError("unsupported PhosSight modification")
            mods.append((position, "Oxidation[M]"))
        numeric, detect, modinfo = encode_sequence(sequence, sorted(mods))
        rt = float(psm["retention_time_min"])
        if not math.isfinite(rt) or rt <= 0:
            raise ValueError("invalid measured retention time")
        title = title_for(run_id, int(psm["native_scan"]), int(psm["charge"]))
        rows.append({**{name: candidate[name] for name in (
            "candidate_id", "spectrum_id", "candidate_sites", "peptide_sequence", "charge")},
            "run_id": run_id, "native_scan": psm["native_scan"],
            "retention_time_min": psm["retention_time_min"], "isoform_sequence": numeric,
            "pdeep_modinfo": modinfo, "title": title})
        detectability.append({"Spectrum": title, "IsoformSequence": numeric, "peptide": detect})
    for psm in psms:
        expected = {(psm["benchmark_psm_id"], (site,)) for site in parse_positions(psm["candidate_sites"])}
        if (not expected or len(expected) != int(psm["candidate_combination_count"])
                or any(counts[key] != 1 for key in expected)):
            raise ValueError("incomplete PhosSight candidate enumeration")
    return rows, detectability


def audit_search_context(source, output):
    """Retain real published values without claiming they form an unfiltered PIN."""
    counts = Counter()

    def rows():
        for row in read_tsv(source):
            if row["target_decoy"] not in {"target", "decoy"}:
                raise ValueError("unknown published target/decoy label")
            if row["psm_qvalue"]:
                raise ValueError("unexpected numeric q-value in published candidate branch")
            counts[row["target_decoy"]] += 1
            yield row

    count = write_tsv(output / "published_search_features.audit.tsv", rows(), AUDIT_FIELDS)
    report = {"source": str(source.resolve()), "source_sha256": sha256(source),
              "psms": count, "target_decoy_counts": dict(counts), "full_pin_ready": False,
              "model_derived_features_available": False, "numeric_qvalues_available": False,
              "note": "Published msms rows only; not an audited unfiltered search/PIN universe."}
    save_json(output / "published_search_context.json", report)
    return report


def prepare(package=DEFAULT_PACKAGE, normalized=OUTPUT / "identifications/normalized_psms.tsv"):
    package = Path(package).resolve()
    common, native = package / "common", package / "native"
    assets = list(read_tsv(common / "run_assets.tsv"))
    if not assets or len({a["run_id"] for a in assets}) != len(assets):
        raise ValueError("missing or duplicate PhosSight run assets")
    runs = {}
    for asset in assets:
        run_id = asset["run_id"]
        source = common / "runs" / run_id
        psms = list(read_tsv(source / "psm_manifest.tsv"))
        candidates = list(read_tsv(source / "candidate_manifest.tsv"))
        rows, detect = encode_candidates(psms, candidates, run_id)
        if not rows or asset["mgf_available"].lower() != "true" or not Path(asset["mgf_path"]).is_file():
            raise ValueError(f"PhosSight candidate spectra unavailable: {run_id}")
        output = native / "phossight" / run_id
        write_tsv(output / "candidate_inputs.tsv", rows, MAPPING_FIELDS)
        write_tsv(output / "autort_input.tsv", (
            {"x": r["isoform_sequence"], "y": r["retention_time_min"], "index": r["candidate_id"]}
            for r in rows), ["x", "y", "index"])
        write_tsv(output / "pdeep3_input.tsv", (
            {"peptide": r["peptide_sequence"], "modinfo": r["pdeep_modinfo"], "charge": r["charge"],
             "Spectrum": r["title"], "IsoformSequence": r["isoform_sequence"]}
            for r in rows), ["peptide", "modinfo", "charge", "Spectrum", "IsoformSequence"])
        write_tsv(output / "phosdetect_input.tsv", detect, ["Spectrum", "IsoformSequence", "peptide"])
        wanted = {int(r["native_scan"]): (r["title"], int(r["charge"])) for r in rows}
        spectra = rewrite_mgf(Path(asset["mgf_path"]), output / "observed.mgf", wanted)
        cfg = [f"model = {PDEEP_MODEL}", "threads = 4", "predict_batch = 4096",
               "mod_no_check =", "mod_check = Oxidation[M],Phospho[Y],Phospho[S],Phospho[T]",
               "min_mod_check = 0", "max_mod_check = 3", "predict_instrument = QE",
               f"predict_input = {output / 'pdeep3_input.tsv'}", "tune_psmlabels =", "test_psmlabels =", ""]
        (output / "pdeep3_zero_shot.cfg").write_text("\n".join(cfg))
        checkpoint = Path(str(PDEEP_MODEL) + ".index")
        report = {"status": "component_inputs_prepared", "psms": len(psms),
                  "candidates": len(rows), "observed_spectra": spectra,
                  "truth_labels_read": False, "all_STY_candidates_used": True,
                  "full_native_rescoring_ready": False, "model_predictions_run": False,
                  "measured_nce": asset["normalized_collision_energy"],
                  "pdeep_mode": "author-pretrained QE checkpoint; not retuned to measured NCE",
                  "pdeep_checkpoint_index_sha256": sha256(checkpoint) if checkpoint.is_file() else "",
                  "fixed_modifications": [], "source_mgf": asset["mgf_path"]}
        save_json(output / "preparation_metadata.json", report)
        runs[run_id] = report
    context = audit_search_context(Path(normalized), package / "audit")
    status_path = native / "tool_input_status.tsv"
    if status_path.is_file():
        statuses = list(read_tsv(status_path))
        for row in statuses:
            if row["method"] != "PhosSight":
                continue
            if row["run_id"] not in runs:
                raise ValueError("PhosSight status references an unprepared run")
            row.update(status="component_inputs_prepared", input_path=str(native / "phossight" / row["run_id"]),
                       missing_requirement="audited unfiltered search/PIN; model-derived rescoring features",
                       detail="all candidate AutoRT/pDeep3/PhosDetect inputs and observed spectra; full rescoring not ready")
        write_tsv(status_path, statuses, STATUS_FIELDS)
        summary_path = native / "materialization_summary.json"
        summary = json.loads(summary_path.read_text())
        summary["status_counts"] = dict(Counter(f"{r['method']}:{r['status']}" for r in statuses))
        summary["all_six_full_workflows_ready"] = False
        save_json(summary_path, summary)
    result = {"status": "component_inputs_prepared", "runs": runs, "published_search_audit": context,
              "full_native_rescoring_ready": False, "predictions_run": False}
    save_json(native / "phossight/preparation_summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--normalized-psms", type=Path, default=OUTPUT / "identifications/normalized_psms.tsv")
    args = parser.parse_args()
    print(json.dumps(prepare(args.package, args.normalized_psms), indent=2))
