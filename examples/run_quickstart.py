#!/usr/bin/env python3
"""Parse the example phosphopeptide strings and print sequence, sites and validity."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phosloc.notation import notation, valid


def main() -> None:
    source = Path(__file__).resolve().parent / "input" / "notation.txt"
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        kind, text = line.split("\t", 1)
        seq, sites, _other = notation(text, kind)
        site_text = ",".join(str(site) for site in sites)
        print(f"{kind}\t{seq}\t{site_text}\t{valid(seq, sites)}")


if __name__ == "__main__":
    main()
