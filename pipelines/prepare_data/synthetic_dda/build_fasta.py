#!/usr/bin/env python3
"""Build Target-Decoy FASTA for pilot MSFragger searches."""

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
import csv
from pathlib import Path

from pipelines.prepare_data.synthetic_dda.config import load_dataset, resolve_path

ROOT = DATA


def reverse_seq(seq: str) -> str:
    return seq[::-1]


def _header_id(name: str) -> str:
    """Return FASTA id text without a leading '>'."""
    return name[1:] if name.startswith(">") else name


def write_target_decoy(sequences: dict[str, str], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as handle:
        for name, seq in sequences.items():
            hid = _header_id(name)
            handle.write(f">{hid}\n")
            handle.write(f"{seq}\n")
            handle.write(f">rev_{hid}\n")
            handle.write(f"{reverse_seq(seq)}\n")
            n += 1
    return n


def from_design_tsv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            seq = (row.get("peptide_sequence") or "").strip().upper()
            if not seq:
                continue
            rid = row.get("record_id") or seq
            # Store bare ids; write_target_decoy adds a single '>'.
            out[f"{rid} {seq}"] = seq
    return out


def from_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    header = None
    chunks: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if header is not None:
                out[header] = "".join(chunks)
            header = _header_id(line)
            chunks = []
        else:
            chunks.append(line.strip())
    if header is not None:
        out[header] = "".join(chunks)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = load_dataset(args.accession, root=root)
    fasta_cfg = cfg.get("fasta") or {}
    out = root / "results" / args.accession / "formal/unified_search/database/target_decoy.fasta"
    if fasta_cfg.get("path"):
        sequences = from_fasta(resolve_path(cfg, fasta_cfg["path"]))
    elif fasta_cfg.get("build_from") == "design_peptides":
        sequences = from_design_tsv(resolve_path(cfg, fasta_cfg["design_tsv"]))
    else:
        raise SystemExit(f"No FASTA recipe for {args.accession}")
    n = write_target_decoy(sequences, out)
    print(f"wrote {out} targets={n} total_entries={n * 2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
