#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd

from .annotate_ms2_36 import convert
from .map_psm_truth import map_records


def make_split(records):
    groups = sorted({record["group_id"] for record in records})
    if len(groups) < 2:
        raise RuntimeError("Pilot needs at least two peptide groups for train/val")
    # The two singleton long-peptide groups form validation; repeated peptide
    # backbones remain together in training for this engineering Pilot.
    val_groups = set(groups[:2]) if len(groups) >= 4 else {groups[0]}
    rows = []
    for record in records:
        rows.append(
            {
                "spectrum_id": record["spectrum_id"],
                "group_id": record["group_id"],
                "split": "val" if record["group_id"] in val_groups else "train",
                "split_scope": "pilot_only",
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Prepare all DeepFLR Pilot data products")
    parser.add_argument("--andromeda", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--mgf", required=True)
    parser.add_argument("--raw-file", default="49")
    parser.add_argument("--max-pep", type=float, default=0.01)
    parser.add_argument("--pilot-root", required=True)
    args = parser.parse_args()
    root = Path(args.pilot_root)
    data_dir = root / "data"
    reports = root / "reports"
    data_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    psm, truth, excluded, source, broad_count = map_records(
        args.andromeda, args.fasta, args.mgf, args.raw_file, args.max_pep
    )
    psm.to_csv(data_dir / "pilot_psm.tsv", sep="\t", index=False)
    truth.to_csv(data_dir / "pilot_truth.tsv", sep="\t", index=False)
    excluded.to_csv(data_dir / "excluded.tsv", sep="\t", index=False)
    (data_dir / "mapped_source_rows.json").write_text(
        json.dumps(source, indent=2, default=str) + "\n", encoding="ascii"
    )
    mapping_qc = pd.DataFrame(
        [
            ("raw_hcd_run_library_sequence_matched_mono_multisty", broad_count),
            ("pep_pass_and_unique_truth", len(psm)),
            ("truth_unique", len(truth)),
            ("truth_engine_conflict", int(truth["truth_conflict_reason"].ne("").sum())),
            ("excluded", len(excluded)),
        ],
        columns=["metric", "value"],
    )
    mapping_qc.to_csv(reports / "mapping_qc.tsv", sep="\t", index=False)
    records, _ = convert(
        data_dir / "mapped_source_rows.json",
        data_dir / "pilot_psm.tsv",
        data_dir / "pilot_truth.tsv",
        data_dir,
        reports,
    )
    split = make_split(records)
    split.to_csv(data_dir / "split_manifest.tsv", sep="\t", index=False)
    print(mapping_qc.to_string(index=False))
    print(split.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
