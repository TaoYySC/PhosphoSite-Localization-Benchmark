#!/usr/bin/env python3
"""Redirect prepared AScorePro options into the nine-tool result directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--scans", type=Path, required=True)
    args = parser.parse_args()
    options = json.loads(args.source.read_text())
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    options.update({
        "scans": str(args.scans.resolve()),
        "out": str((args.raw_dir / "top_summary.tsv").resolve()),
        "candidate_out": str((args.raw_dir / "candidate_scores.tsv").resolve()),
        "error_out": str((args.raw_dir / "errors.tsv").resolve()),
        "max_peptides": max(int(options.get("max_peptides", 200)), 20000),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(options, indent=2) + "\n")


if __name__ == "__main__":
    main()
