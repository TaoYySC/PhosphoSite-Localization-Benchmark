#!/usr/bin/env python3
"""Build the PXD000138 Target-Decoy FASTA from the deposited IPI library."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import DATA


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    sequence: list[str] = []
    with path.open(encoding="utf-8", errors="strict") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(sequence).upper()))
                header = line[1:]
                sequence = []
            elif line:
                sequence.append(line)
    if header is not None:
        records.append((header, "".join(sequence).upper()))
    return records


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for header, sequence in records:
            handle.write(f">{header}\n")
            handle.write(f"{sequence}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DATA)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "data/PXD000138/009606_IPI_v3_72_with_P_Lib_062111.fasta"
    database = root / "results/PXD000138/formal/unified_search/database"
    target = database / "target.fasta"
    target_decoy = database / "target_decoy.fasta"
    records = read_fasta(source)
    if not records:
        raise SystemExit(f"empty FASTA: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    decoys = [(f"rev_{header}", sequence[::-1]) for header, sequence in records]
    write_fasta(target_decoy, records + decoys)
    checksums = database / "checksums.sha256"
    checksums.write_text(
        f"{sha256_file(target)}  target.fasta\n"
        f"{sha256_file(target_decoy)}  target_decoy.fasta\n",
        encoding="utf-8",
    )
    print(f"targets={len(records)} decoys={len(decoys)} fasta={target_decoy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
