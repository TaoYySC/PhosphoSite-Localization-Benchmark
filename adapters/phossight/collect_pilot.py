#!/usr/bin/env python3
"""Collect native PhosSight Pilot scores and apply the published fusion rule."""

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
from phosloc.paths import CODE, DATA as DATA_ROOT

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


ROOT = DATA_ROOT
PILOT = ROOT / "results/PhosSight/pilot"
DATA = PILOT / "data"
INFERENCE = PILOT / "inference"
AUDIT = PILOT / "audit"


def read_table(path: Path, delimiter: str = "\t") -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_table(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def number(value: str | float | None) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def normalized_modinfo(value: str) -> str:
    parts = [part for part in value.strip().strip(";").split(";") if part]
    return ";".join(sorted(parts, key=lambda item: int(item.split(",", 1)[0])))


def stable_base10_probabilities(scores: list[float]) -> list[float]:
    scaled = [score * math.log(10.0) / 10.0 for score in scores]
    offset = max(scaled)
    weights = [math.exp(value - offset) for value in scaled]
    total = sum(weights)
    return [value / total for value in weights]


def winner_rows(rows: list[dict], probability_field: str, method: str, truth: dict[str, int]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["spectrum_id"]].append(row)
    output = []
    for spectrum_id, candidates in grouped.items():
        ranked = sorted(candidates, key=lambda row: (-float(row[probability_field]), int(row["candidate_site"])))
        top_probability = float(ranked[0][probability_field])
        tied = [row for row in ranked if math.isclose(float(row[probability_field]), top_probability, rel_tol=1e-12, abs_tol=1e-12)]
        predicted_sites = ";".join(str(row["candidate_site"]) for row in tied)
        runner_up = float(ranked[len(tied)][probability_field]) if len(tied) < len(ranked) else top_probability
        true_site = truth[spectrum_id]
        output.append(
            {
                "spectrum_id": spectrum_id,
                "title": ranked[0]["title"],
                "method": method,
                "predicted_sites": predicted_sites,
                "tie_count": len(tied),
                "top_probability": f"{top_probability:.12g}",
                "runner_up_probability": f"{runner_up:.12g}",
                "probability_margin": f"{top_probability - runner_up:.12g}",
                "true_site": true_site,
                "truth_match": str(any(int(row["candidate_site"]) == true_site for row in tied)).lower(),
                "component_status": ranked[0]["component_status"],
                "failure_reason": ranked[0]["failure_reason"],
            }
        )
    return sorted(output, key=lambda row: int(row["spectrum_id"].rsplit("=", 1)[1]))


def main() -> None:
    candidates = read_table(DATA / "candidate_inputs.tsv")
    truth_rows = read_table(ROOT / "results/DeepFLR/pilot/data/pilot_truth.tsv")
    truth = {row["spectrum_id"]: int(row["true_sites"]) for row in truth_rows if row["spectrum_id"] in {item["spectrum_id"] for item in candidates}}

    phosphors_rows = read_table(INFERENCE / "phosphors/results/49.csv", delimiter=",")
    phosphors = {}
    for row in phosphors_rows:
        site_match = re.search(r"(\d+)$", row["Isoform.Sites"])
        if not site_match:
            continue
        phosphors[(row["Spectrum.Name"], int(site_match.group(1)))] = row

    autort_pretrained = {row["index"]: row for row in read_table(INFERENCE / "autort/pretrained/candidates.tsv")}
    autort_finetuned_path = INFERENCE / "autort/finetuned/candidates.tsv"
    autort_finetuned = {row["index"]: row for row in read_table(autort_finetuned_path)} if autort_finetuned_path.exists() else {}

    entropy_rows = read_table(INFERENCE / "pdeep3/pretrained/spectral_entropy.tsv")
    entropy = {
        (row["SpectrumName"], row["Peptide"], normalized_modinfo(row["ModInfo"]), int(float(row["Charge"]))): row
        for row in entropy_rows
    }
    detectability = {
        (row["Spectrum"], row["IsoformSequence"]): row
        for row in read_table(INFERENCE / "phosdetect/predictions.tsv")
    }

    rows = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        title = candidate["title"]
        site = int(candidate["candidate_sites"])
        failures = []
        phosphors_row = phosphors.get((title, site))
        autort_row = autort_pretrained.get(candidate_id)
        entropy_row = entropy.get((title, candidate["sequence"], normalized_modinfo(candidate["pdeep_modinfo"]), int(float(candidate["charge"]))))
        detectability_row = detectability.get((title, candidate["isoform_sequence"]))
        for name, value in (
            ("PhosphoRS", phosphors_row),
            ("AutoRT", autort_row),
            ("pDeep3_entropy", entropy_row),
            ("PhosDetect", detectability_row),
        ):
            if value is None:
                failures.append(f"missing_{name}")

        observed_rt = number(candidate["retention_time_min"])
        predicted_rt = number(autort_row.get("y_pred") if autort_row else None)
        rt_ratio = None
        if observed_rt and predicted_rt and observed_rt > 0 and predicted_rt > 0:
            rt_ratio = min(observed_rt, predicted_rt) / max(observed_rt, predicted_rt)
        else:
            failures.append("invalid_rt_ratio")

        rows.append(
            {
                "candidate_id": candidate_id,
                "spectrum_id": candidate["spectrum_id"],
                "title": title,
                "split": candidate["split"],
                "peptide_sequence": candidate["sequence"],
                "candidate_site": site,
                "isoform_sequence": candidate["isoform_sequence"],
                "pdeep_modinfo": normalized_modinfo(candidate["pdeep_modinfo"]),
                "true_site": truth[candidate["spectrum_id"]],
                "is_truth": str(site == truth[candidate["spectrum_id"]]).lower(),
                "phosphors_score": number(phosphors_row.get("Isoform.Score") if phosphors_row else None),
                "phosphors_probability": number(phosphors_row.get("Isoform.Probability") if phosphors_row else None),
                "observed_rt_min": observed_rt,
                "autort_pretrained_rt_min": predicted_rt,
                "autort_finetuned_rt_min": number(autort_finetuned.get(candidate_id, {}).get("y_pred")),
                "rt_ratio": rt_ratio,
                "pdeep_dot_product": number(entropy_row.get("dot_product") if entropy_row else None),
                "pdeep_spectral_angle": number(entropy_row.get("spectral_contrast_angle") if entropy_row else None),
                "pdeep_entropy": number(entropy_row.get("entropy") if entropy_row else None),
                "phosdetect_score": number(detectability_row.get("prediction") if detectability_row else None),
                "component_status": "complete" if not failures else "failed",
                "failure_reason": ";".join(failures),
            }
        )

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["spectrum_id"]].append(row)
    for candidates_for_spectrum in grouped.values():
        max_rt = max((row["rt_ratio"] or 0.0) for row in candidates_for_spectrum)
        max_entropy = max((row["pdeep_entropy"] or 0.0) for row in candidates_for_spectrum)
        max_detect = max((row["phosdetect_score"] or 0.0) for row in candidates_for_spectrum)
        combined_scores = []
        for row in candidates_for_spectrum:
            row["rt_ratio_normalized"] = (row["rt_ratio"] / max_rt) if max_rt else None
            row["pdeep_entropy_normalized"] = (row["pdeep_entropy"] / max_entropy) if max_entropy else None
            row["phosdetect_normalized"] = (row["phosdetect_score"] / max_detect) if max_detect else None
            components = (
                row["phosphors_score"],
                row["rt_ratio_normalized"],
                row["pdeep_entropy_normalized"],
                row["phosdetect_normalized"],
            )
            if row["component_status"] == "complete" and all(value is not None for value in components):
                combined = float(components[0]) * float(components[1]) * float(components[2]) * float(components[3])
            else:
                combined = 0.0
            row["full_combined_score"] = combined
            combined_scores.append(combined)
        probabilities = stable_base10_probabilities(combined_scores)
        for row, probability in zip(candidates_for_spectrum, probabilities):
            row["full_probability"] = probability

    fields = [
        "candidate_id", "spectrum_id", "title", "split", "peptide_sequence", "candidate_site",
        "isoform_sequence", "pdeep_modinfo", "true_site", "is_truth", "phosphors_score",
        "phosphors_probability", "observed_rt_min", "autort_pretrained_rt_min", "autort_finetuned_rt_min",
        "rt_ratio", "rt_ratio_normalized", "pdeep_dot_product", "pdeep_spectral_angle", "pdeep_entropy",
        "pdeep_entropy_normalized", "phosdetect_score", "phosdetect_normalized", "full_combined_score",
        "full_probability", "component_status", "failure_reason",
    ]
    write_table(INFERENCE / "candidate_component_scores.tsv", rows, fields)
    phosphors_winners = winner_rows(rows, "phosphors_probability", "PhosphoRS-only", truth)
    full_winners = winner_rows(rows, "full_probability", "Full-PhosSight-prePercolator", truth)
    write_table(INFERENCE / "phosphors_only.tsv", phosphors_winners)
    write_table(INFERENCE / "full_phossight.tsv", full_winners)

    final_rows = []
    for row in full_winners:
        final_rows.append(
            {
                **row,
                "percolator_status": "BLOCKED",
                "percolator_reason": "frozen seven-PSM set has no genuine search-engine decoys",
            }
        )
    write_table(INFERENCE / "PhosSightResults.txt", final_rows)

    expected = {(row["spectrum_id"], int(row["candidate_sites"])) for row in candidates}
    deepflr = {
        (row["spectrum_id"], int(row["candidate_sites"]))
        for row in read_table(ROOT / "results/DeepFLR/pilot/inference/scratch_pxd000138/candidate_manifest.tsv")
    }
    prosit = {
        (row["spectrum_id"], int(row["candidate_site"]))
        for row in read_table(ROOT / "results/PrositPTM/pilot/inference/scratch_seed101/candidate_predictions.tsv")
    }
    summary = {
        "psm_count": len(grouped),
        "candidate_count": len(rows),
        "complete_candidate_count": sum(row["component_status"] == "complete" for row in rows),
        "phosphors_truth_matches": sum(row["truth_match"] == "true" for row in phosphors_winners),
        "full_truth_matches": sum(row["truth_match"] == "true" for row in full_winners),
        "probability_sums": {key: sum(float(row["full_probability"]) for row in value) for key, value in grouped.items()},
        "candidate_set_matches_deepflr": expected == deepflr,
        "candidate_set_matches_prosit_ptm": expected == prosit,
        "percolator_status": "BLOCKED",
        "percolator_reason": "No genuine decoys in the frozen seven-PSM evaluation set; no decoys were fabricated.",
    }
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "pilot_result_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
