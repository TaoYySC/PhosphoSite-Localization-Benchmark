#!/usr/bin/env python3
"""Parse in-code phosphopeptide strings and print sequence, sites and validity."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phosloc.notation import notation, valid


SAMPLES = (
    ("encoded", "AAAsYAA"),
    ("plain", "AAAS[Phospho (STY)]AA"),
    ("hash", "AAAS#AA"),
)


def main() -> None:
    for kind, text in SAMPLES:
        seq, sites, _other = notation(text, kind)
        site_text = ",".join(str(site) for site in sites)
        print(f"{kind}\t{seq}\t{site_text}\t{valid(seq, sites)}")


if __name__ == "__main__":
    main()
