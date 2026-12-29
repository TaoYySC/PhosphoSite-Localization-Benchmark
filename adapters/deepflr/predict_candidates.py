#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertConfig

from .common import (
    decoration_for_candidate,
    enumerate_site_combinations,
    modified_sequence_from_decoration,
)
from .train_scratch import (
    DeepFLRDataset,
    build_model,
    collate_batch,
    load_vocab,
    model_inputs,
)


def main():
    parser = argparse.ArgumentParser(description="Predict all legal phosphosite candidates")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    source_records = json.loads(Path(args.data).read_text(encoding="ascii"))
    candidate_records = []
    manifest = []
    for source in source_records:
        base_decoration = source["decoration"]
        n_phospho = base_decoration.count(1)
        for sites in enumerate_site_combinations(source["sequence"], n_phospho):
            decoration = decoration_for_candidate(
                source["sequence"], base_decoration, sites
            )
            candidate_id = "{}|sites={}".format(
                source["spectrum_id"], ",".join(map(str, sites))
            )
            candidate_records.append(
                {
                    **source,
                    "spectrum_id": candidate_id,
                    "decoration": decoration,
                }
            )
            manifest.append(
                {
                    "candidate_id": candidate_id,
                    "spectrum_id": source["spectrum_id"],
                    "candidate_sites": ";".join(map(str, sites)),
                    "modified_sequence": modified_sequence_from_decoration(
                        source["sequence"], decoration
                    ),
                }
            )
    vocab = load_vocab(args.vocab)
    loader = DataLoader(
        DeepFLRDataset(candidate_records, vocab),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    metadata = checkpoint["metadata"]
    model = build_model(args.upstream, BertConfig(**metadata["config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    predictions = []
    prediction_ids = []
    with torch.no_grad():
        for batch in loader:
            output = model(**model_inputs(batch, device))["pred"].cpu().numpy()
            for row, candidate_id in enumerate(batch["spectrum_id"]):
                length = int(batch["peptide_length"][row])
                predictions.append(output[row, : (length - 1) * 36].reshape(length - 1, 36))
                prediction_ids.append(candidate_id)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "candidate_spectra.npz",
        candidate_id=np.asarray(prediction_ids, dtype=object),
        prediction=np.asarray(predictions, dtype=object),
    )
    import pandas as pd

    pd.DataFrame(manifest).to_csv(
        output_dir / "candidate_manifest.tsv", sep="\t", index=False
    )
    (output_dir / "prediction_metadata.json").write_text(
        json.dumps(
            {
                "checkpoint_id": metadata["experiment_id"],
                "checkpoint_path": str(Path(args.checkpoint).resolve()),
                "method": "DeepFLR",
                "candidate_count": len(manifest),
                "truth_fields_read": False,
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print("predicted {} candidates".format(len(manifest)))


if __name__ == "__main__":
    main()
