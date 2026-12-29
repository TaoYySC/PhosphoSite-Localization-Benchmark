#!/usr/bin/env python3
"""Restore PTMProphetParser from Philosopher's go-bindata source archive."""

from __future__ import annotations

import argparse
import ast
import gzip
import re
import zipfile
from pathlib import Path


PATTERN = re.compile(
    rb'var _ptmprophetparser = \[\]byte\("(.*)"\)\n\nfunc ptmprophetparserBytes',
    re.DOTALL,
)


def extract(archive: Path, output: Path) -> None:
    with zipfile.ZipFile(archive) as handle:
        source = handle.read("bindata.go")
    match = PATTERN.search(source)
    if match is None:
        raise ValueError("PTMProphetParser go-bindata payload not found")
    literal = (b'b"' + match.group(1) + b'"').decode("ascii")
    compressed = ast.literal_eval(literal)
    binary = gzip.decompress(compressed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(binary)
    output.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.archive, args.output)


if __name__ == "__main__":
    main()
