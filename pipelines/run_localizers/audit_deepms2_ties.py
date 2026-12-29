#!/usr/bin/env python3
"""Recover native candidate scores and truth-independent tied Top-1 views.

Historical prediction tables are never changed. Exact exported-score equality,
native zero delta and the historical numpy near-tie rule remain separate fields.
"""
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

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from pipelines.run_localizers.audit_campaign import ROOT, CAMPAIGN, DATASETS, freeze_for, read_tsv, atomic_text

OUT = ROOT / "results/nine_method_benchmark/evaluation_v1/deepms2_audit"
NATIVE = ROOT / "results/three_methods_reproduction/DeepMS2-phospho"


def modification_sites(peptide, symbol):
    positions, position = [], 0
    for character in peptide:
        if character.isalpha():
            position += 1
        elif character == symbol:
            positions.append(position)
    return tuple(positions)


def phosphosites(peptide):
    return modification_sites(peptide, "*")


def summarize_candidates(rows):
    ordered = sorted(rows, key=lambda r: (-float(r["score"]), phosphosites(r["peptide"])))
    scores = [float(r["score"]) for r in ordered]
    if not scores or not all(math.isfinite(s) for s in scores):
        raise ValueError("Missing or nonfinite native candidate scores")
    exact = [r for r in ordered if float(r["score"]) == scores[0]]
    sites = sorted(set(phosphosites(r["peptide"]) for r in exact))
    near = [r for r in ordered if abs(float(r["score"]) - scores[0]) <= 1e-12 + 1e-5 * abs(scores[0])]
    return ordered, exact, sites, len(near)


def reference_key(row):
    return row["peptide"], int(float(row["charge"]))


def native_top_candidates(rows):
    """Use native rank/delta to avoid equality introduced by CSV score rounding."""
    ranked = sorted(rows, key=lambda r: int(r["rank"]))
    top = [ranked[0]]
    for previous, current in zip(ranked, ranked[1:]):
        if float(previous["deltaScore"]) != 0:
            break
        top.append(current)
    return top


def iter_msp(path):
    """Yield modified sequence, charge, numerical peak fingerprint and count."""
    name, comment, peaks = None, "", []

    def finish():
        if name is None:
            return None
        sequence, charge = name.rsplit("/", 1)
        aa = list(sequence)
        mods = re.search(r"(?:^| )Mods=([^ ]+)", comment)
        if mods:
            for mod in mods.group(1).split("/")[1:]:
                pos, _, label = mod.split(",", 2)
                if label in {"Phospho", "PhosphoS", "PhosphoT", "PhosphoY", "Oxidation"}:
                    aa[int(pos)] += "@" if label == "Oxidation" else "*"
        # The native matcher consumes m/z and intensity, not fragment labels.
        normalized = json.dumps(sorted(peaks), separators=(",", ":"))
        return ("".join(aa), int(charge)), hashlib.sha256(normalized.encode()).hexdigest(), len(peaks)

    with path.open() as handle:
        for line in handle:
            if line.startswith("Name: "):
                record = finish()
                if record:
                    yield record
                name, comment, peaks = line[6:].strip(), "", []
            elif line.startswith("Comment: "):
                comment = line[9:].strip()
            elif line.strip() and line[0].isdigit():
                fields = line.split()
                peaks.append((float(fields[0]), float(fields[1])))
        record = finish()
        if record:
            yield record


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_dataset(ds):
    frozen = read_tsv(freeze_for(ds))
    ids = {r["psm_id"]: r for r in frozen}
    campaign = read_tsv(CAMPAIGN / ds / "DeepMS2-phospho/standardized_predictions.tsv")
    states = {r["psm_id"]: r for r in campaign}
    if set(states) != set(ids):
        raise ValueError(f"Campaign/frozen PSM mismatch: {ds}")
    groups, origin = defaultdict(list), {}
    inputs, references = [], {}
    variants = ["full", "supplement"] if ds == "PXD000138" else ["full"]
    for variant in variants:
        work = NATIVE / ds / variant
        mapping = {r["spectrum"]: r["psm_id"] for r in read_tsv(work / "psm_map.tsv")}
        source = work / "spectral_matching.result.csv"
        inputs.append({"path": str(source), "sha256": sha(source)})
        with source.open(newline="") as handle:
            for row in csv.DictReader(handle):
                psm_id = mapping.get(row["spectrum"])
                if psm_id not in ids:
                    continue
                if psm_id in origin and origin[psm_id] != variant:
                    raise ValueError(f"Overlapping native variants: {psm_id}")
                origin[psm_id] = variant
                groups[psm_id].append(row)
        wanted = {reference_key(r) for pid, rows in groups.items() if origin[pid] == variant
                  for r in native_top_candidates(rows)
                  if states[pid].get("failure_reason") == "tied_top_score"}
        found = defaultdict(list)
        for path in sorted((work / "msp").glob("*.msp")):
            inputs.append({"path": str(path), "sha256": sha(path)})
            for key, fingerprint, count in iter_msp(path):
                if key in wanted:
                    found[key].append((fingerprint, count, str(path)))
        references[variant] = found

    destination = OUT / ds
    destination.mkdir(parents=True, exist_ok=True)
    psm_rows, tie_rows, stats = [], [], Counter()
    candidate_path = destination / "candidate_scores.tsv"
    with candidate_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "psm_id", "spectrum_id", "candidate_sites",
            "modified_peptide", "charge", "native_rank", "native_score", "native_delta_score", "source_variant"], delimiter="\t")
        writer.writeheader()
        for psm in frozen:
            pid = psm["psm_id"]
            state = states[pid]
            row = {"dataset": ds, "psm_id": pid, "spectrum_id": psm["spectrum_id"],
                "charge": psm["charge"], "native_failure_reason": state.get("failure_reason", ""),
                "candidate_count_expected": psm["candidate_count"], "candidate_count_observed": 0,
                "deterministic_top1_sites": "", "top_score": "", "exact_tied_sites": "",
                "exact_tie_count": "", "legacy_near_tie_count": "", "native_zero_delta": "",
                "native_top_sites": "", "native_top_reference_count": "", "native_top_site_count": "",
                "unique_localization": False, "candidate_coverage_complete": False,
                "phosphosite_coverage_complete": False, "expanded_reference_candidates": False,
                "tie_score_class": "", "tied_reference_class": ""}
            if pid not in groups:
                if state.get("failure_reason") != "unsupported_charge":
                    raise ValueError(f"Unexplained missing candidates: {pid}")
                stats["unsupported_charge"] += 1
                stats[f"unsupported_charge_{psm['charge']}"] += 1
                psm_rows.append(row)
                continue
            ordered, tied, sites, near_count = summarize_candidates(groups[pid])
            allowed = {int(s) for s in psm["candidate_sites"].split(";")}
            observed = [phosphosites(r["peptide"]) for r in ordered]
            if any(len(s) != 1 or s[0] not in allowed for s in observed):
                raise ValueError(f"Invalid native candidate sites: {pid}")
            if any(re.sub("[^A-Z]", "", r["peptide"]) != psm["peptide_sequence"] for r in ordered):
                raise ValueError(f"Native sequence mismatch: {pid}")
            complete = len(observed) == len(set(observed)) == len(allowed) and {s[0] for s in observed} == allowed
            native_top = min(ordered, key=lambda r: int(r["rank"]))
            native_tops = native_top_candidates(ordered)
            native_sites = sorted(set(phosphosites(r["peptide"]) for r in native_tops))
            native_tie = float(native_top["deltaScore"]) == 0
            if native_tie != (state.get("failure_reason") == "tied_top_score"):
                raise ValueError(f"Native/adapter tie discrepancy: {pid}")
            row.update(candidate_count_observed=len(ordered), candidate_coverage_complete=complete,
                deterministic_top1_sites=";".join(map(str, native_sites[0])), top_score=native_top["score"],
                exact_tied_sites="|".join(";".join(map(str, s)) for s in sites),
                exact_tie_count=len(sites), legacy_near_tie_count=near_count,
                native_zero_delta=native_tie, unique_localization=len(native_sites) == 1,
                native_top_sites="|".join(";".join(map(str, s)) for s in native_sites),
                native_top_reference_count=len(native_tops), native_top_site_count=len(native_sites),
                phosphosite_coverage_complete={s[0] for s in observed} == allowed,
                expanded_reference_candidates=len(observed) > len(allowed))
            stats["scored_psms"] += 1
            stats["candidate_rows"] += len(ordered)
            stats["incomplete_candidate_psms"] += not complete
            stats["exported_exact_ties"] += len(sites) > 1
            stats["legacy_near_ties"] += near_count > 1
            stats["expanded_reference_psms"] += len(observed) > len(allowed)
            stats["missing_phosphosite_candidates"] += {s[0] for s in observed} != allowed
            stats["export_rounding_added_tie_psms"] += len(sites) > 1 and not native_tie
            if native_tie:
                row["tie_score_class"] = "all_candidates_zero" if all(float(r["score"]) == 0 for r in ordered) else "positive_top_tie"
                stats["native_tied_psms"] += 1
                stats[row["tie_score_class"]] += 1
                stats["native_tie_single_phosphosite" if len(native_sites) == 1 else "native_tie_multiple_phosphosites"] += 1
                found = references[origin[pid]]
                ref_groups = [found.get(reference_key(r), []) for r in native_tops]
                if any(not g for g in ref_groups):
                    ref_class = "reference_missing"
                elif any(len(g) != 1 for g in ref_groups):
                    ref_class = "multiple_reference_entries"
                else:
                    hashes = {g[0][0] for g in ref_groups}
                    ref_class = "identical_peak_arrays" if len(hashes) == 1 else "distinct_peak_arrays"
                row["tied_reference_class"] = ref_class
                stats[ref_class] += 1
                for candidate, refs in zip(native_tops, ref_groups):
                    tie_rows.append({"dataset": ds, "psm_id": pid, "candidate_sites": ";".join(map(str, phosphosites(candidate["peptide"]))),
                        "modified_peptide": candidate["peptide"], "native_score": candidate["score"],
                        "reference_entries": len(refs), "reference_peak_sha256": "|".join(r[0] for r in refs),
                        "reference_peak_counts": "|".join(str(r[1]) for r in refs),
                        "reference_paths": "|".join(r[2] for r in refs)})
            for candidate in ordered:
                writer.writerow(dict(dataset=ds, psm_id=pid, spectrum_id=psm["spectrum_id"],
                    candidate_sites=";".join(map(str, phosphosites(candidate["peptide"]))),
                    modified_peptide=candidate["peptide"], charge=candidate["charge"],
                    native_rank=candidate["rank"], native_score=candidate["score"],
                    native_delta_score=candidate["deltaScore"], source_variant=origin[pid]))
            psm_rows.append(row)
    write_rows(destination / "psm_tie_view.tsv", psm_rows)
    if tie_rows:
        write_rows(destination / "tied_candidate_reference_index.tsv", tie_rows)
    inputs.append({"path": str(freeze_for(ds)), "sha256": sha(freeze_for(ds))})
    atomic_text(destination / "provenance.json", json.dumps({"inputs": inputs,
        "tie_break": "native highest-score group recovered from rank and consecutive zero deltas, then lowest numeric site tuple; no truth input",
        "near_tie": "abs(score-top) <= 1e-12 + 1e-5*abs(top), matching legacy numpy.isclose defaults",
        "native_tie": "native rank-1 deltaScore == 0; exported score equality audited separately",
        "native_outputs_modified": False}, indent=2) + "\n")
    result = {"dataset": ds, "input_psms": len(frozen), **dict(stats)}
    print(json.dumps(result), flush=True)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [audit_dataset(ds) for ds in DATASETS]
    totals = Counter()
    for result in results:
        totals.update({k: v for k, v in result.items() if k != "dataset"})
    atomic_text(OUT / "summary.json", json.dumps({"datasets": results, "totals": dict(totals)}, indent=2) + "\n")
    print("TOTAL " + json.dumps(dict(totals)))
    audit_modification_space()


def audit_modification_space():
    """Inspect fixed oxidation identity without treating a filtered score as a rerun."""
    reports, details = [], []
    for ds in DATASETS:
        frozen = {r["psm_id"]: r for r in read_tsv(freeze_for(ds))}
        states = {r["psm_id"]: r for r in read_tsv(CAMPAIGN / ds / "DeepMS2-phospho/standardized_predictions.tsv")}
        views = {r["psm_id"]: r for r in read_tsv(OUT / ds / "psm_tie_view.tsv")}
        counts = Counter()
        affected = defaultdict(list)
        for row in read_tsv(OUT / ds / "candidate_scores.tsv"):
            psm = frozen[row["psm_id"]]
            expected = tuple(sorted(int(s) for s in psm.get("oxidation_sites", "").split(";") if s))
            actual = modification_sites(row["modified_peptide"], "@")
            if expected != actual:
                counts["reference_rows_with_other_oxidation_sites"] += 1
                affected[row["psm_id"]].append(row)
        counts["psms_with_other_oxidation_references"] = len(affected)
        for pid, psm in frozen.items():
            state = states[pid]
            expected = tuple(sorted(int(s) for s in psm.get("oxidation_sites", "").split(";") if s))
            if state.get("original") and modification_sites(state["original"], "@") != expected:
                counts["query_oxidation_mismatch"] += 1
            if pid not in affected:
                continue
            top_count = int(views[pid]["native_top_reference_count"])
            off_top = [r for r in affected[pid] if int(r["native_rank"]) <= top_count]
            counts["psms_with_other_oxidation_top_reference"] += bool(off_top)
            counts["native_ties_with_other_oxidation_references"] += state.get("failure_reason") == "tied_top_score"
            details.append({"dataset": ds, "psm_id": pid, "frozen_oxidation_sites": ";".join(map(str, expected)),
                "other_oxidation_reference_count": len(affected[pid]), "other_oxidation_top_reference_count": len(off_top),
                "native_tie": state.get("failure_reason") == "tied_top_score",
                "native_top_site_count": views[pid]["native_top_site_count"]})
        reports.append({"dataset": ds, **dict(counts)})
    totals = Counter()
    for report in reports:
        totals.update({k: v for k, v in report.items() if k != "dataset"})
    write_rows(OUT / "oxidation_candidate_mismatches.tsv", details)
    atomic_text(OUT / "modification_space_summary.json", json.dumps({"datasets": reports,
        "totals": dict(totals), "rescored": False,
        "limitation": "Native alignment jointly uses all reference spectra; filtering existing scores does not reproduce a fixed-modification rerun."}, indent=2) + "\n")
    print("MODIFICATIONS " + json.dumps(dict(totals)), flush=True)


if __name__ == "__main__":
    main()
