#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig

from .common import normalize_ions, sha256_file, sha256_json


def add_upstream_to_path(upstream):
    sys.dont_write_bytecode = True
    path = str(Path(upstream).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


def load_vocab(path):
    import fastNLP

    return fastNLP.Vocabulary().load(str(path))


def build_model(upstream, config=None):
    add_upstream_to_path(upstream)
    from Bertmodel import _2deepchargeModelms2_bert

    return _2deepchargeModelms2_bert(config or BertConfig())


def validate_split(records, split_frame):
    ids = {record["spectrum_id"] for record in records}
    manifest_ids = set(split_frame["spectrum_id"])
    if ids != manifest_ids:
        raise ValueError("split manifest IDs differ from training records")
    if split_frame["spectrum_id"].duplicated().any():
        raise ValueError("duplicate spectrum_id in split manifest")
    group_splits = split_frame.groupby("group_id")["split"].nunique()
    leaking = group_splits[group_splits > 1]
    if len(leaking):
        raise ValueError("group leakage: {}".format(list(leaking.index)))
    if not {"train", "val"}.issubset(set(split_frame["split"])):
        raise ValueError("split manifest must contain train and val")


class DeepFLRDataset(Dataset):
    def __init__(self, records, vocab):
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
        target = normalize_ions(record["ions"]).reshape(-1)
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
            "target": target,
        }


def collate_batch(items):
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


def model_inputs(batch, device):
    keys = [
        "input_ids",
        "peptide_tokens",
        "peptide_length",
        "charge",
        "decoration",
        "decoration_ids",
        "pnumber",
    ]
    return {key: batch[key].to(device) for key in keys}


def state_digest(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, loader, device):
    model.eval()
    rows = []
    losses = []
    with torch.no_grad():
        for batch in loader:
            prediction = model(**model_inputs(batch, device))["pred"]
            target = batch["target"].to(device)
            loss = torch.nn.functional.mse_loss(prediction, target)
            losses.append(float(loss.item()))
            for index, sid in enumerate(batch["spectrum_id"]):
                length = int(batch["peptide_length"][index])
                width = (length - 1) * 36
                pred = prediction[index, :width]
                gold = target[index, :width]
                cosine = torch.nn.functional.cosine_similarity(pred, gold, dim=0).item()
                rows.append(
                    {
                        "spectrum_id": sid,
                        "peptide_length": length,
                        "mse": torch.nn.functional.mse_loss(pred, gold).item(),
                        "cosine": cosine,
                    }
                )
    return float(np.mean(losses)), rows


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    records = json.loads(Path(args.data).read_text(encoding="ascii"))
    split = pd.read_csv(args.split_manifest, sep="\t")
    validate_split(records, split)
    split_by_id = split.set_index("spectrum_id")["split"].to_dict()
    train_records = [record for record in records if split_by_id[record["spectrum_id"]] == "train"]
    val_records = [record for record in records if split_by_id[record["spectrum_id"]] == "val"]
    vocab = load_vocab(args.vocab)
    train_loader = DataLoader(
        DeepFLRDataset(train_records, vocab),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        DeepFLRDataset(val_records, vocab),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    device = torch.device(args.device)
    config = BertConfig()
    model = build_model(args.upstream, config).to(device)
    initial_digest = state_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    log_rows = []
    best_val = float("inf")
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            prediction = model(**model_inputs(batch, device))["pred"]
            target = batch["target"].to(device)
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        val_loss, _ = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": val_loss,
            "optimizer_steps": len(losses),
        }
        log_rows.append(row)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
        print(row)
    final_digest = state_digest(model)
    val_loss, predictions = evaluate(model, val_loader, device)
    metadata = {
        "experiment_id": "scratch_pxd000138_pilot",
        "init_mode": "scratch",
        "model_constructor": "_2deepchargeModelms2_bert(BertConfig())",
        "from_pretrained_model_weights": False,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "state_dict_keys": sorted(model.state_dict()),
        "config": config.to_dict(),
        "config_sha256": sha256_json(config.to_dict()),
        "vocab_path": str(Path(args.vocab).resolve()),
        "vocab_sha256": sha256_file(args.vocab),
        "data_sha256": sha256_file(args.data),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "seed": args.seed,
        "optimizer": "AdamW",
        "scheduler": None,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_validation_epoch": best_epoch,
        "best_validation_mse": best_val,
        "initial_state_sha256": initial_digest,
        "final_state_sha256": final_digest,
        "parameters_updated": initial_digest != final_digest,
        "upstream_commit": subprocess.check_output(
            ["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True
        ).strip(),
        "trainer_sha256": sha256_file(__file__),
        "train_sample_count": len(train_records),
        "validation_sample_count": len(val_records),
    }
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metadata": metadata,
    }
    checkpoint_path = output / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    pd.DataFrame(log_rows).to_csv(output / "training_log.tsv", sep="\t", index=False)
    pd.DataFrame(predictions).to_csv(
        output / "validation_predictions.tsv", sep="\t", index=False
    )
    (output / "checkpoint_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    reloaded = build_model(args.upstream, BertConfig(**metadata["config"])).to(device)
    loaded = torch.load(checkpoint_path, map_location=device)
    reloaded.load_state_dict(loaded["model_state_dict"], strict=True)
    original_batch = next(iter(val_loader))
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        before = model(**model_inputs(original_batch, device))["pred"]
        after = reloaded(**model_inputs(original_batch, device))["pred"]
    reload_max_abs_diff = float(torch.max(torch.abs(before - after)).item())
    metadata["reload_prediction_max_abs_diff"] = reload_max_abs_diff
    metadata["checkpoint_sha256"] = sha256_file(checkpoint_path)
    (output / "checkpoint_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Strict scratch DeepFLR Pilot trainer")
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    metadata = train(args)
    print(json.dumps({key: metadata[key] for key in ["parameter_count", "parameters_updated", "reload_prediction_max_abs_diff"]}, indent=2))


if __name__ == "__main__":
    main()
