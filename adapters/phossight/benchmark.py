#!/usr/bin/env python3
"""Train/evaluate the PhosSight PhosDetect candidate-level component.

PhosSight DDA is a fusion workflow (PhosphoRS, AutoRT, pDeep3 and
PhosDetect).  This adapter trains the neural PhosDetect component on the
benchmark candidate set and reports it explicitly as a candidate-level
auxiliary model.  It does not claim to reproduce the complete DDA fusion
workflow or replace its statistical components.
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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = DATA
PHOSDETECT = ROOT / "tools/PhosSight/Phosdetect"
sys.path.insert(0, str(PHOSDETECT))
from model import biGRU_Detect_Improved_V2  # noqa: E402


AA_TO_ID = {
    "Z": 0,
    "A": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6,
    "H": 7,
    "I": 8,
    "K": 9,
    "L": 10,
    "M": 11,
    "N": 12,
    "P": 13,
    "Q": 14,
    "R": 15,
    "S": 16,
    "T": 17,
    "V": 18,
    "W": 19,
    "Y": 20,
    "s": 21,
    "t": 22,
    "y": 23,
}


def encode(sequence: str, length: int) -> list[int]:
    return [AA_TO_ID.get(value, 0) for value in sequence.ljust(length, "Z")]


class CandidateDataset(Dataset):
    def __init__(self, rows: list[dict], max_length: int):
        self.sequences = torch.tensor([encode(row["phosdetect_peptide"], max_length) for row in rows], dtype=torch.long)
        self.labels = torch.tensor([float(row["candidate_label"]) for row in rows], dtype=torch.float32)
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


class InferenceCandidateDataset(Dataset):
    """Sequence-only dataset for frozen checkpoints.

    Keeping benchmark candidate labels out of the DataLoader makes the
    zero-shot exposure boundary explicit: the model receives sequence tensors
    only, and truth is joined after inference for evaluation.
    """

    def __init__(self, rows: list[dict], max_length: int):
        self.sequences = torch.tensor(
            [encode(row["phosdetect_peptide"], max_length) for row in rows],
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index]


def digest(model) -> str:
    value = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        value.update(key.encode("utf-8"))
        value.update(tensor.detach().cpu().numpy().tobytes())
    return value.hexdigest()


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_evaluation_checkpoint(path: Path, device, official_pretrained: bool, max_length: int):
    checkpoint = torch.load(path, map_location=device)
    if official_pretrained:
        if not isinstance(checkpoint, dict) or "model_state_dict" in checkpoint:
            raise ValueError("expected the official raw PhosDetect state_dict")
        return checkpoint, {
            "in_features": 10,
            "out_features": 20,
            "num_layers": 2,
            "dropout": 0.3,
            "max_length": max_length,
        }
    if "model_state_dict" not in checkpoint or "config" not in checkpoint:
        raise ValueError("adapter checkpoint must contain model_state_dict and config")
    return checkpoint["model_state_dict"], checkpoint["config"]


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = []
    correct = 0
    total = 0
    criterion = nn.BCELoss()
    with torch.set_grad_enabled(training):
        for sequences, labels in loader:
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(sequences).reshape(-1)
            loss = criterion(prediction, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            correct += int(((prediction >= 0.5) == (labels >= 0.5)).sum().item())
            total += len(labels)
    return float(np.mean(losses)), float(correct / total if total else 0.0)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    frame = pd.read_csv(args.candidate_manifest, sep="\t")
    train_rows = frame[frame["split"] == "train"].to_dict(orient="records")
    validation_rows = frame[frame["split"] == "validation"].to_dict(orient="records")
    max_length = int(frame["phosdetect_peptide"].astype(str).str.len().max())
    train_loader = DataLoader(CandidateDataset(train_rows, max_length), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    validation_loader = DataLoader(CandidateDataset(validation_rows, max_length), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    device = torch.device(args.device)
    model = biGRU_Detect_Improved_V2(args.in_features, args.out_features, args.num_layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    initial_digest = digest(model)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = None
    best_state = None
    logs = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, validation_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        }
        logs.append(row)
        print(json.dumps(row), flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no PhosDetect checkpoint was selected")
    model.load_state_dict(best_state, strict=True)
    checkpoint = output / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "in_features": args.in_features,
                "out_features": args.out_features,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "max_length": max_length,
            },
        },
        checkpoint,
    )
    metadata = {
        "status": "passed",
        "method": "PhosSight-PhosDetect",
        "scope": "formal PXD000138 benchmark candidate-level auxiliary model",
        "candidate_manifest": str(Path(args.candidate_manifest).resolve()),
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "best_validation_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "train_candidates": len(train_rows),
        "validation_candidates": len(validation_rows),
        "positive_train_candidates": int(sum(row["candidate_label"] for row in train_rows)),
        "positive_validation_candidates": int(sum(row["candidate_label"] for row in validation_rows)),
        "initial_state_sha256": initial_digest,
        "final_state_sha256": digest(model),
        "parameters_updated": initial_digest != digest(model),
        "truth_used_for_training": "candidate_label derived from benchmark truth; no search-engine localization",
        "complete_phossight_fusion": False,
        "checkpoint": str(checkpoint.resolve()),
    }
    pd.DataFrame(logs).to_csv(output / "training_log.tsv", sep="\t", index=False)
    (output / "checkpoint_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="ascii")
    print(json.dumps(metadata, indent=2), flush=True)


def evaluate(args):
    frame = pd.read_csv(args.candidate_manifest, sep="\t")
    psm = pd.read_csv(args.benchmark_psm, sep="\t")
    if args.split != "all":
        psm = psm[psm["split"] == args.split].copy()
    selected = set(psm["spectrum_id"])
    frame = frame[frame["spectrum_id"].isin(selected)].copy()
    device = torch.device(args.device)
    state_dict, config = load_evaluation_checkpoint(
        Path(args.checkpoint), device, args.official_pretrained, args.max_length
    )
    max_length = int(config["max_length"])
    if int(frame["phosdetect_peptide"].astype(str).str.len().max()) > max_length:
        raise ValueError("candidate peptide exceeds checkpoint maximum length")
    inference_only = bool(args.official_pretrained)
    dataset = (
        InferenceCandidateDataset(frame.to_dict(orient="records"), max_length)
        if inference_only
        else CandidateDataset(frame.to_dict(orient="records"), max_length)
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    model = biGRU_Detect_Improved_V2(config["in_features"], config["out_features"], config["num_layers"], config["dropout"]).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    probabilities = []
    with torch.no_grad():
        for batch in loader:
            sequences = batch if inference_only else batch[0]
            probabilities.extend(model(sequences.to(device)).reshape(-1).detach().cpu().numpy().tolist())
    frame["score"] = probabilities
    if "candidate_label" in frame.columns:
        frame["is_truth"] = frame["candidate_label"].astype(int).eq(1)
    psm_by_id = psm.set_index("spectrum_id").to_dict(orient="index")
    summaries = []
    for spectrum_id, group in frame.groupby("spectrum_id", sort=False):
        ordered = group.sort_values(["score", "candidate_sites"], ascending=[False, True])
        top = float(ordered.iloc[0]["score"])
        winners = ordered[np.isclose(ordered["score"].astype(float), top, atol=1e-12)]
        runner = float(ordered.iloc[len(winners)]["score"]) if len(winners) < len(ordered) else np.nan
        truth_value = psm_by_id[spectrum_id].get("truth_sites", "")
        truth = "" if pd.isna(truth_value) else str(truth_value)
        summaries.append(
            {
                "spectrum_id": spectrum_id,
                "split": args.split,
                "predicted_sites": ";".join(winners["candidate_sites"].astype(str)),
                "truth_sites": truth,
                "top_score": top,
                "runner_up_score": runner,
                "score_margin": top - runner if np.isfinite(runner) else np.nan,
                "tie_count": len(winners),
                "truth_match": (
                    any(str(value) == truth for value in winners["candidate_sites"])
                    if truth
                    else None
                ),
                "candidate_count": len(ordered),
                "charge": int(psm_by_id[spectrum_id]["charge"]),
                "peptide_length": len(psm_by_id[spectrum_id]["peptide_sequence"]),
                "candidate_STY_count": int(psm_by_id[spectrum_id]["candidate_count"]),
            }
        )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "candidate_scores.tsv", sep="\t", index=False)
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(output / "localization_summary.tsv", sep="\t", index=False)
    metrics = {
        "method": "PhosDetect-pretrained-only" if args.official_pretrained else "PhosSight-PhosDetect",
        "split": args.split,
        "input_psms": len(psm),
        "scored_psms": len(summary_frame),
        "candidate_count": len(frame),
        "coverage": float(len(summary_frame) / len(psm)) if len(psm) else 0.0,
        "top1_accuracy": (
            float(summary_frame["truth_match"].dropna().astype(bool).mean())
            if len(summary_frame) and summary_frame["truth_match"].notna().any()
            else None
        ),
        "mean_score_margin": float(summary_frame["score_margin"].mean()) if len(summary_frame) else 0.0,
        "truth_source": (
            "benchmark ground truth used only for final evaluation"
            if len(summary_frame) and summary_frame["truth_match"].notna().any()
            else "not_loaded_during_inference"
        ),
        "complete_phossight_fusion": False,
        "interpretation": "candidate-level detectability component; not full PhosSight DDA fusion",
        "checkpoint_sha256": file_sha256(Path(args.checkpoint)),
        "official_pretrained": bool(args.official_pretrained),
        "truth_used_for_training": False if args.official_pretrained else "candidate labels from train split",
        "truth_tensors_passed_to_model": False if args.official_pretrained else True,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="ascii")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--candidate-manifest", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--learning-rate", type=float, default=5e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-5)
    train_parser.add_argument("--in-features", type=int, default=10)
    train_parser.add_argument("--out-features", type=int, default=20)
    train_parser.add_argument("--num-layers", type=int, default=2)
    train_parser.add_argument("--dropout", type=float, default=0.3)
    train_parser.add_argument("--seed", type=int, default=101)
    train_parser.set_defaults(func=train)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--candidate-manifest", required=True)
    eval_parser.add_argument("--benchmark-psm", required=True)
    eval_parser.add_argument("--output-dir", required=True)
    eval_parser.add_argument(
        "--split", choices=["train", "validation", "holdout", "all"], default="holdout"
    )
    eval_parser.add_argument("--device", default="cuda")
    eval_parser.add_argument("--batch-size", type=int, default=512)
    eval_parser.add_argument("--official-pretrained", action="store_true")
    eval_parser.add_argument("--max-length", type=int, default=53)
    eval_parser.set_defaults(func=evaluate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
