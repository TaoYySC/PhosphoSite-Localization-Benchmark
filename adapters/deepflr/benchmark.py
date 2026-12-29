#!/usr/bin/env python3
"""Train and evaluate DeepFLR on the frozen PXD000138 benchmark.

The benchmark target is the truth-candidate experimental 36-channel spectrum
constructed by the common input layer.  Search-engine localization is never
used by this module.  During evaluation every legal candidate is predicted
and scored against its candidate-specific observed ion vector; truth is read
only for the final metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig

from .train_scratch import build_model, collate_batch, load_vocab, model_inputs


def read_records(path: Path) -> list[dict]:
    archive = np.load(path, allow_pickle=True)
    data = {key: archive[key] for key in archive.files}
    records = []
    for index in range(len(data["psm_id"])):
        records.append(
            {
                "psm_id": str(data["psm_id"][index]),
                "search_psm_id": str(data["search_psm_id"][index]),
                "spectrum_id": str(data["spectrum_id"][index]),
                "sequence": str(data["sequence"][index]),
                "decoration": [int(value) for value in data["decoration"][index]],
                "charge": int(data["charge"][index]),
                "split": str(data["split"][index]),
                "ions": np.asarray(data["target"][index], dtype=np.float32),
            }
        )
    return records


class BenchmarkDataset(Dataset):
    def __init__(self, records: list[dict], vocab):
        self.records = records
        self.vocab = vocab
        self.cls_index = len(vocab)
        self.sep_index = len(vocab) + 1

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        sequence = record["sequence"]
        peptide_tokens = [self.vocab.to_index(residue) for residue in sequence]
        input_ids = []
        decoration_ids = []
        for residue_index, token in enumerate(peptide_tokens):
            input_ids.extend([self.cls_index if residue_index == 0 else self.sep_index, token])
            decoration_ids.extend([0, int(record["decoration"][residue_index])])
        return {
            "spectrum_id": record["spectrum_id"],
            "sequence": sequence,
            "input_ids": input_ids,
            "decoration_ids": decoration_ids,
            "peptide_tokens": peptide_tokens,
            "decoration": [int(value) for value in record["decoration"]],
            "peptide_length": len(sequence),
            "charge": int(record["charge"]),
            "pnumber": int(record["decoration"].count(1)),
            "target": np.asarray(record["ions"], dtype=np.float32).reshape(-1),
        }


def collate_benchmark(items):
    batch_size = len(items)
    max_length = max(item["peptide_length"] for item in items)
    result = {
        "spectrum_id": [item["spectrum_id"] for item in items],
        "sequence_text": [item["sequence"] for item in items],
        "input_ids": torch.zeros((batch_size, max_length * 2), dtype=torch.long),
        "decoration_ids": torch.zeros((batch_size, max_length * 2), dtype=torch.long),
        "peptide_tokens": torch.zeros((batch_size, max_length), dtype=torch.long),
        "decoration": torch.zeros((batch_size, max_length), dtype=torch.long),
        "peptide_length": torch.tensor([item["peptide_length"] for item in items], dtype=torch.long),
        "charge": torch.tensor([item["charge"] for item in items], dtype=torch.long),
        "pnumber": torch.tensor([item["pnumber"] for item in items], dtype=torch.long),
        "target": torch.zeros((batch_size, (max_length - 1) * 36), dtype=torch.float32),
    }
    for row, item in enumerate(items):
        length = item["peptide_length"]
        result["input_ids"][row, : length * 2] = torch.tensor(item["input_ids"])
        result["decoration_ids"][row, : length * 2] = torch.tensor(item["decoration_ids"])
        result["peptide_tokens"][row, :length] = torch.tensor(item["peptide_tokens"])
        result["decoration"][row, :length] = torch.tensor(item["decoration"])
        result["target"][row, : (length - 1) * 36] = torch.from_numpy(item["target"])
    return result


def loader(records, vocab, batch_size, shuffle):
    return DataLoader(
        BenchmarkDataset(records, vocab),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_benchmark,
    )


def digest_model(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_external_state_dict(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """Load an official DeepFLR model object or a benchmark checkpoint."""
    loaded = torch.load(path, map_location=device)
    if isinstance(loaded, dict) and "model_state_dict" in loaded:
        return loaded["model_state_dict"]
    if isinstance(loaded, dict) and "state_dict" in loaded:
        return loaded["state_dict"]
    if isinstance(loaded, dict) and loaded and all(torch.is_tensor(value) for value in loaded.values()):
        return loaded
    if hasattr(loaded, "state_dict"):
        return loaded.state_dict()
    raise TypeError(f"unsupported DeepFLR checkpoint format: {type(loaded)!r}")


def export_pretrained(args):
    device = torch.device(args.device)
    model = build_model(args.upstream, BertConfig()).to(device)
    state_dict = load_external_state_dict(Path(args.official_checkpoint), device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "passed",
        "method": "DeepFLR-pretrained-spectrum-only",
        "scope": "official released DeepFLR checkpoint, zero-shot localization benchmark",
        "initialization": "official_released_checkpoint",
        "official_checkpoint": str(Path(args.official_checkpoint).resolve()),
        "upstream": str(Path(args.upstream).resolve()),
        "vocab": str(Path(args.vocab).resolve()),
        "device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "final_state_sha256": digest_model(model),
        "parameters_updated": False,
        "truth_used_for_training": False,
        "complete_deepflr_flr_workflow": False,
    }
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, output / "checkpoint.pt")
    (output / "checkpoint_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(metadata, indent=2), flush=True)


def run_epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = []
    with torch.set_grad_enabled(training):
        for batch in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(**model_inputs(batch, device))["pred"]
            target = batch["target"].to(device, non_blocking=True)
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite DeepFLR loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data = read_records(Path(args.data))
    split = pd.read_csv(args.split_manifest, sep="\t")
    split_by_spectrum = split.set_index("spectrum_id")["split"].to_dict()
    if set(split_by_spectrum) != {record["spectrum_id"] for record in data}:
        raise ValueError("split manifest and DeepFLR record IDs differ")
    group_splits = split.groupby("group_id")["split"].nunique()
    if (group_splits > 1).any():
        raise ValueError("split manifest contains group leakage")
    train_records = [record for record in data if split_by_spectrum[record["spectrum_id"]] == "train"]
    validation_records = [record for record in data if split_by_spectrum[record["spectrum_id"]] == "validation"]
    vocab = load_vocab(args.vocab)
    train_loader = loader(train_records, vocab, args.batch_size, True)
    validation_loader = loader(validation_records, vocab, args.batch_size, False)

    device = torch.device(args.device)
    model = build_model(args.upstream, BertConfig()).to(device)
    if args.initial_checkpoint:
        model.load_state_dict(
            load_external_state_dict(Path(args.initial_checkpoint), device), strict=True
        )
    initial_digest = digest_model(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_epoch = None
    log_rows = []
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        validation_loss = run_epoch(model, validation_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        log_rows.append(row)
        print(json.dumps(row), flush=True)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no DeepFLR checkpoint was selected")
    model.load_state_dict(best_state, strict=True)
    final_digest = digest_model(model)
    metadata = {
        "status": "passed",
        "method": "DeepFLR",
        "scope": "formal PXD000138 benchmark training",
        "data": str(Path(args.data).resolve()),
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "upstream": str(Path(args.upstream).resolve()),
        "vocab": str(Path(args.vocab).resolve()),
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "best_validation_epoch": best_epoch,
        "best_validation_mse": best_loss,
        "train_psms": len(train_records),
        "validation_psms": len(validation_records),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "initial_state_sha256": initial_digest,
        "final_state_sha256": final_digest,
        "parameters_updated": initial_digest != final_digest,
        "initialization": "external_checkpoint" if args.initial_checkpoint else "random",
        "initial_checkpoint": (
            str(Path(args.initial_checkpoint).resolve()) if args.initial_checkpoint else None
        ),
        "truth_used_for_training": "truth candidate selects the observed target; no search localization",
    }
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(checkpoint, output / "checkpoint.pt")
    pd.DataFrame(log_rows).to_csv(output / "training_log.tsv", sep="\t", index=False)
    (output / "checkpoint_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="ascii")
    print(json.dumps(metadata, indent=2), flush=True)


def candidate_decoration(sequence: str, candidate_sites: str, oxidation_sites: str) -> list[int]:
    decoration = [0] * len(sequence)
    oxidation_text = "" if str(oxidation_sites).lower() == "nan" else str(oxidation_sites)
    for value in oxidation_text.split(";"):
        if value:
            position = int(value)
            decoration[position - 1] = 2
    for value in str(candidate_sites).split(";"):
        if value:
            position = int(value)
            decoration[position - 1] = 1
    return decoration


def load_candidate_observed(package: Path, rows: list[dict]) -> dict[str, np.ndarray]:
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["run_id"]].append(row)
    observed = {}
    for run_id, run_rows in by_run.items():
        archive = np.load(package / "native/candidate_ions" / str(run_id) / "candidate_ions.npz", allow_pickle=True)
        candidate_ids = archive["candidate_id"]
        deep_values = archive["deepflr_values"]
        deep_offsets = archive["deepflr_offsets"]
        ids = {str(value): index for index, value in enumerate(candidate_ids)}
        for row in run_rows:
            index = ids[row["candidate_id"]]
            start = int(deep_offsets[index])
            end = int(deep_offsets[index + 1])
            observed[row["candidate_id"]] = np.asarray(deep_values[start:end], dtype=np.float32)
    return observed


def evaluate(args):
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    metadata = checkpoint["metadata"]
    device = torch.device(args.device)
    model = build_model(args.upstream, BertConfig()).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    vocab = load_vocab(args.vocab)
    candidates = pd.read_csv(args.candidate_manifest, sep="\t").to_dict(orient="records")
    psm = pd.read_csv(args.benchmark_psm, sep="\t")
    split = pd.read_csv(args.split_manifest, sep="\t")
    selected = (
        set(split["spectrum_id"])
        if args.split == "all"
        else set(split.loc[split["split"] == args.split, "spectrum_id"])
    )
    psm = psm[psm["spectrum_id"].isin(selected)].copy()
    psm_by_id = psm.set_index("spectrum_id").to_dict(orient="index")
    candidates = [row for row in candidates if row["spectrum_id"] in selected]
    observed = load_candidate_observed(Path(args.package), candidates)

    prediction_rows = []
    by_psm_scores = defaultdict(list)
    for start in range(0, len(candidates), args.batch_size):
        chunk = candidates[start : start + args.batch_size]
        records = []
        for row in chunk:
            psm_row = psm_by_id[row["spectrum_id"]]
            records.append(
                {
                    "spectrum_id": row["candidate_id"],
                    "sequence": row["sequence"],
                    "decoration": candidate_decoration(row["sequence"], row["candidate_sites"], psm_row["oxidation_sites"]),
                    "charge": int(row["charge"]),
                    "ions": np.zeros((len(row["sequence"]) - 1, 36), dtype=np.float32),
                }
            )
        batch = collate_benchmark(
            [BenchmarkDataset(records, vocab)[index] for index in range(len(records))]
        )
        with torch.no_grad():
            predicted = model(**model_inputs(batch, device))["pred"].detach().cpu().numpy()
        for index, row in enumerate(chunk):
            length = len(row["sequence"])
            prediction = predicted[index, : (length - 1) * 36]
            experimental = observed[row["candidate_id"]].reshape(-1)
            denominator = float(np.linalg.norm(prediction) * np.linalg.norm(experimental))
            score = float(np.dot(prediction.reshape(-1), experimental) / denominator) if denominator else 0.0
            item = {
                "candidate_id": row["candidate_id"],
                "spectrum_id": row["spectrum_id"],
                "split": row["split"],
                "candidate_sites": row["candidate_sites"],
                "raw_score": score,
            }
            prediction_rows.append(item)
            by_psm_scores[row["spectrum_id"]].append(item)

    summary_rows = []
    for spectrum_id, items in by_psm_scores.items():
        ordered = sorted(items, key=lambda item: (-item["raw_score"], item["candidate_sites"]))
        top_score = ordered[0]["raw_score"]
        winners = [item for item in ordered if np.isclose(item["raw_score"], top_score, atol=1e-12)]
        runner = ordered[len(winners)]["raw_score"] if len(winners) < len(ordered) else np.nan
        truth_value = psm_by_id[spectrum_id].get("truth_sites", "")
        truth = "" if pd.isna(truth_value) else str(truth_value)
        truth_match = (
            any(str(item["candidate_sites"]) == truth for item in winners)
            if truth
            else None
        )
        summary_rows.append(
            {
                "spectrum_id": spectrum_id,
                "split": args.split,
                "predicted_sites": ";".join(str(item["candidate_sites"]) for item in winners),
                "truth_sites": truth,
                "top_score": top_score,
                "runner_up_score": runner,
                "score_margin": top_score - runner if np.isfinite(runner) else np.nan,
                "tie_count": len(winners),
                "truth_match": truth_match,
                "candidate_count": len(items),
                "charge": int(psm_by_id[spectrum_id]["charge"]),
                "peptide_length": len(psm_by_id[spectrum_id]["peptide_sequence"]),
                "candidate_STY_count": int(psm_by_id[spectrum_id]["candidate_count"]),
                "localization_disagreement": "",
            }
        )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction_rows).to_csv(output / "candidate_scores.tsv", sep="\t", index=False)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(output / "localization_summary.tsv", sep="\t", index=False)
    metrics = {
        "method": metadata.get("method", "DeepFLR"),
        "split": args.split,
        "input_psms": len(psm),
        "scored_psms": len(summary_frame),
        "candidate_count": len(prediction_rows),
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
        "checkpoint_id": metadata.get("final_state_sha256"),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="ascii")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--split-manifest", required=True)
    train_parser.add_argument("--upstream", required=True)
    train_parser.add_argument("--vocab", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--learning-rate", type=float, default=2e-5)
    train_parser.add_argument("--weight-decay", type=float, default=1e-2)
    train_parser.add_argument("--seed", type=int, default=101)
    train_parser.add_argument("--initial-checkpoint")
    train_parser.set_defaults(func=train)

    pretrained_parser = sub.add_parser("export-pretrained")
    pretrained_parser.add_argument("--official-checkpoint", required=True)
    pretrained_parser.add_argument("--upstream", required=True)
    pretrained_parser.add_argument("--vocab", required=True)
    pretrained_parser.add_argument("--output-dir", required=True)
    pretrained_parser.add_argument("--device", default="cpu")
    pretrained_parser.set_defaults(func=export_pretrained)

    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--upstream", required=True)
    eval_parser.add_argument("--vocab", required=True)
    eval_parser.add_argument("--candidate-manifest", required=True)
    eval_parser.add_argument("--benchmark-psm", required=True)
    eval_parser.add_argument("--split-manifest", required=True)
    eval_parser.add_argument("--package", required=True)
    eval_parser.add_argument("--output-dir", required=True)
    eval_parser.add_argument(
        "--split", default="holdout", choices=["train", "validation", "holdout", "all"]
    )
    eval_parser.add_argument("--device", default="cuda")
    eval_parser.add_argument("--batch-size", type=int, default=128)
    eval_parser.set_defaults(func=evaluate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
