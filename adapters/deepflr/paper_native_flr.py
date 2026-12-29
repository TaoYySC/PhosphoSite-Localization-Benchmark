#!/usr/bin/env python3
"""Run DeepFLR's native target-decoy localization and FLR estimation.

The fixed benchmark target candidates are not filtered or altered.  This
module adds the sequence-swap localization decoys described by the released
DeepFLR code, scores them against the same experimental spectra, and writes a
separate paper-native acceptance analysis based on delta score and estimated
FLR.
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

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BertConfig

from pipelines.prepare_data.benchmark_inputs.build_candidate_ions import (
    candidate_decoration as ion_candidate_decoration,
    deepflr_theoretical,
    nearest_peak_intensities,
    normalize_deepflr,
    parse_mgf,
)
from adapters.deepflr.benchmark import (
    BenchmarkDataset,
    build_model,
    collate_benchmark,
    load_external_state_dict,
    model_inputs,
)
from adapters.deepflr.train_scratch import load_vocab


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_sites(value: object) -> tuple[int, ...]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    text = str(value).strip()
    if not text:
        return ()
    return tuple(int(item) for item in text.replace(",", ";").split(";") if item)


def make_decoys(psm: pd.DataFrame, seed: int) -> list[dict]:
    """Generate the released mono-phosphopeptide sequence-swap decoys.

    DeepFLR pairs each STY target position with a sampled non-STY position,
    swaps the residues, and phosphorylates the moved STY residue.  Modified
    residues and fixed-modification cysteines are excluded from sampling.
    """

    rng = random.Random(seed)
    rows: list[dict] = []
    for record in psm.sort_values("spectrum_id").itertuples(index=False):
        sequence = str(record.peptide_sequence)
        target_sites = tuple(sorted(parse_sites(record.candidate_sites)))
        oxidation = set(parse_sites(record.oxidation_sites))
        eligible = [
            position
            for position, residue in enumerate(sequence, start=1)
            if residue not in "STY" and residue != "C" and position not in oxidation
        ]
        if len(eligible) >= len(target_sites):
            sampled = rng.sample(eligible, len(target_sites))
        else:
            sampled = list(eligible)
        for target_site, decoy_site in zip(target_sites, sampled):
            decoy_sequence = list(sequence)
            decoy_sequence[target_site - 1], decoy_sequence[decoy_site - 1] = (
                decoy_sequence[decoy_site - 1],
                decoy_sequence[target_site - 1],
            )
            decoy_sequence_text = "".join(decoy_sequence)
            if decoy_sequence_text[decoy_site - 1] not in "STY":
                raise RuntimeError("DeepFLR decoy swap did not move an STY residue")
            rows.append(
                {
                    "candidate_id": (
                        f"{record.spectrum_id}|deepflr_decoy={target_site}>{decoy_site}"
                    ),
                    "spectrum_id": str(record.spectrum_id),
                    "run_id": int(record.run_id),
                    "native_scan": int(record.native_scan),
                    "charge": int(record.charge),
                    "sequence": decoy_sequence_text,
                    "candidate_sites": str(decoy_site),
                    "source_target_site": str(target_site),
                    "oxidation_sites": ";".join(str(value) for value in sorted(oxidation)),
                    "is_decoy": True,
                }
            )
    return rows


def load_spectra(run_assets: Path, decoys: list[dict]) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    assets = pd.read_csv(run_assets, sep="\t")
    mgf_by_run = {
        int(row.run_id): Path(str(row.mgf_path))
        for row in assets.itertuples(index=False)
        if bool(row.mgf_available)
    }
    requested: dict[int, set[int]] = defaultdict(set)
    for row in decoys:
        requested[row["run_id"]].add(row["native_scan"])
    spectra: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for run_id in sorted(requested):
        if run_id not in mgf_by_run:
            raise ValueError(f"missing MGF asset for run {run_id}")
        run_spectra = parse_mgf(mgf_by_run[run_id], requested[run_id])
        if set(run_spectra) != requested[run_id]:
            raise ValueError(f"run {run_id} is missing requested DeepFLR spectra")
        spectra.update({(run_id, scan): values for scan, values in run_spectra.items()})
    return spectra


def score_decoys(args: argparse.Namespace, decoys: list[dict]) -> pd.DataFrame:
    device = torch.device(args.device)
    model = build_model(args.upstream, BertConfig()).to(device)
    model.load_state_dict(
        load_external_state_dict(Path(args.checkpoint), device), strict=True
    )
    model.eval()
    vocab = load_vocab(args.vocab)
    spectra = load_spectra(Path(args.run_assets), decoys)

    rows = []
    for start in range(0, len(decoys), args.batch_size):
        chunk = decoys[start : start + args.batch_size]
        records = []
        observed = []
        for row in chunk:
            oxidation = parse_sites(row["oxidation_sites"])
            decoration = ion_candidate_decoration(
                row["sequence"], (int(row["candidate_sites"]),), oxidation
            )
            mz, intensity = spectra[(row["run_id"], row["native_scan"])]
            theoretical = deepflr_theoretical(row["sequence"], decoration)
            matched = nearest_peak_intensities(
                mz, intensity, theoretical, args.fragment_tolerance_da
            )
            observed.append(normalize_deepflr(matched).reshape(-1))
            records.append(
                {
                    "spectrum_id": row["candidate_id"],
                    "sequence": row["sequence"],
                    "decoration": decoration.astype(int).tolist(),
                    "charge": row["charge"],
                    "ions": np.zeros_like(matched, dtype=np.float32),
                }
            )
        dataset = BenchmarkDataset(records, vocab)
        batch = collate_benchmark([dataset[index] for index in range(len(dataset))])
        with torch.no_grad():
            predicted = model(**model_inputs(batch, device))["pred"].detach().cpu().numpy()
        for index, row in enumerate(chunk):
            length = len(row["sequence"])
            prediction = predicted[index, : (length - 1) * 36].reshape(-1)
            experimental = observed[index]
            denominator = float(np.linalg.norm(prediction) * np.linalg.norm(experimental))
            score = float(np.dot(prediction, experimental) / denominator) if denominator else 0.0
            rows.append({**row, "raw_score": score})
    return pd.DataFrame(rows)


def winner_table(
    targets: pd.DataFrame, decoys: pd.DataFrame, psm: pd.DataFrame
) -> pd.DataFrame:
    truth = psm.set_index("spectrum_id")["truth_sites"].astype(str).to_dict()
    targets = targets.copy()
    targets["is_decoy"] = False
    targets["candidate_sites"] = targets["candidate_sites"].astype(str)
    decoys = decoys.copy()
    decoys["candidate_sites"] = decoys["candidate_sites"].astype(str)
    combined = pd.concat(
        [
            targets[["candidate_id", "spectrum_id", "candidate_sites", "raw_score", "is_decoy"]],
            decoys[["candidate_id", "spectrum_id", "candidate_sites", "raw_score", "is_decoy"]],
        ],
        ignore_index=True,
    )
    rows = []
    for spectrum_id, group in combined.groupby("spectrum_id", sort=False):
        ordered = group.sort_values(
            ["raw_score", "is_decoy", "candidate_id"],
            ascending=[False, True, True],
        )
        winner = ordered.iloc[0]
        target_ordered = ordered[~ordered["is_decoy"]]
        if bool(winner["is_decoy"]):
            reference_score = float(target_ordered.iloc[0]["raw_score"])
        elif len(target_ordered) > 1:
            reference_score = float(target_ordered.iloc[1]["raw_score"])
        else:
            reference_score = float("nan")
        delta = (
            float(winner["raw_score"]) - reference_score
            if np.isfinite(reference_score)
            else float("nan")
        )
        rows.append(
            {
                "spectrum_id": spectrum_id,
                "winner_candidate_id": winner["candidate_id"],
                "winner_sites": winner["candidate_sites"],
                "winner_score": float(winner["raw_score"]),
                "winner_is_decoy": bool(winner["is_decoy"]),
                "reference_target_score": reference_score,
                "delta_score": delta,
                "truth_sites": truth[spectrum_id],
                "truth_match": (
                    not bool(winner["is_decoy"])
                    and str(winner["candidate_sites"]) == truth[spectrum_id]
                ),
            }
        )
    return pd.DataFrame(rows)


def estimate_flr(
    winners: pd.DataFrame, target_candidates: int, decoy_candidates: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if decoy_candidates == 0:
        raise ValueError("DeepFLR FLR estimation requires localization decoys")
    scale = (target_candidates + decoy_candidates) / decoy_candidates
    finite = winners[np.isfinite(winners["delta_score"])].copy()
    curve_rows = []
    running_min = 1.0
    for cutoff in sorted(finite["delta_score"].unique()):
        accepted = finite[finite["delta_score"] >= cutoff]
        decoy_winners = int(accepted["winner_is_decoy"].sum())
        raw_flr = scale * decoy_winners / len(accepted) if len(accepted) else 1.0
        running_min = min(running_min, raw_flr)
        curve_rows.append(
            {
                "delta_cutoff": float(cutoff),
                "raw_estimated_flr": float(raw_flr),
                "estimated_flr": float(running_min),
                "winner_psms": int(len(accepted)),
                "decoy_winner_psms": decoy_winners,
                "target_winner_psms": int(len(accepted) - decoy_winners),
            }
        )
    curve = pd.DataFrame(curve_rows)
    flr_by_delta = curve.set_index("delta_cutoff")["estimated_flr"].to_dict()
    winners = winners.copy()
    winners["estimated_flr"] = winners["delta_score"].map(flr_by_delta)
    return winners, curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--target-scores", required=True)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--benchmark-psm", required=True)
    parser.add_argument("--run-assets", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["train", "validation", "holdout"], default="holdout")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--fragment-tolerance-da", type=float, default=0.02)
    parser.add_argument("--flr-threshold", type=float, default=0.01)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    psm = pd.read_csv(args.benchmark_psm, sep="\t", keep_default_na=False)
    psm = psm[psm["split"].eq(args.split)].copy()
    candidates = pd.read_csv(args.candidate_manifest, sep="\t", keep_default_na=False)
    candidates = candidates[candidates["split"].eq(args.split)].copy()
    targets = pd.read_csv(args.target_scores, sep="\t", keep_default_na=False)
    targets = targets[targets["spectrum_id"].isin(set(psm["spectrum_id"]))].copy()
    expected_ids = set(candidates["candidate_id"].astype(str))
    if set(targets["candidate_id"].astype(str)) != expected_ids:
        raise ValueError("target score candidate IDs differ from the frozen split")
    if len(targets) != int(psm["candidate_count"].astype(int).sum()):
        raise ValueError("target score count differs from the frozen split")

    decoy_rows = make_decoys(psm, args.seed)
    decoys = score_decoys(args, decoy_rows)
    winners = winner_table(targets, decoys, psm)
    winners, curve = estimate_flr(winners, len(targets), len(decoys))
    accepted = winners[
        (~winners["winner_is_decoy"])
        & (winners["estimated_flr"] <= args.flr_threshold)
    ].copy()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    decoys.to_csv(output / "decoy_candidate_scores.tsv", sep="\t", index=False)
    winners.to_csv(output / "psm_delta_scores.tsv", sep="\t", index=False)
    curve.to_csv(output / "estimated_flr_curve.tsv", sep="\t", index=False)
    accepted.to_csv(output / "accepted_target_psms.tsv", sep="\t", index=False)
    metrics = {
        "status": "passed",
        "method": "DeepFLR paper-native target-decoy FLR",
        "split": args.split,
        "fixed_cohort_psms": int(len(psm)),
        "target_candidates": int(len(targets)),
        "decoy_candidates": int(len(decoys)),
        "winner_psms": int(len(winners)),
        "decoy_winner_psms": int(winners["winner_is_decoy"].sum()),
        "flr_threshold": float(args.flr_threshold),
        "accepted_target_psms": int(len(accepted)),
        "accepted_correct_psms": int(accepted["truth_match"].sum()),
        "accepted_empirical_true_flr": (
            float(1.0 - accepted["truth_match"].mean()) if len(accepted) else None
        ),
        "accepted_correct_yield": float(accepted["truth_match"].sum() / len(psm)),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(Path(args.checkpoint)),
        "decoy_seed": int(args.seed),
        "decoy_definition": "released DeepFLR mono-phosphopeptide STY/non-STY residue swap",
        "delta_definition": "winner score minus best competing target score",
        "estimated_flr_definition": "((target candidates + decoy candidates) / decoy candidates) * decoy winners / all winners, monotone minimum",
        "cohort_filtering": False,
        "truth_use": "holdout truth used only for empirical evaluation of accepted target winners",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
