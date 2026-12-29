#!/usr/bin/env python3
"""List or stage synthetic DDA reference tables that live in the data root."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, find_data

from pipelines.prepare_data.synthetic_dda.config import load_all

PARAMS_REL = Path("results/PXD000138/formal/unified_search/config/primary_msfragger.params")
PARAMS_SRC = CODE / "configs/primary_msfragger.params"


def yaml_relatives(root: Path) -> list[Path]:
    relatives = []
    for cfg in load_all(root=root).values():
        phase1 = cfg.get("phase1") or {}
        fasta = cfg.get("fasta") or {}
        for key in ("validation_tsv", "design_tsv", "presence_tsv", "native_truth_chain", "statistics_json"):
            value = phase1.get(key) or fasta.get(key)
            if value:
                relatives.append(Path(value))
        if fasta.get("design_tsv"):
            relatives.append(Path(fasta["design_tsv"]))
        if fasta.get("path"):
            relatives.append(Path(fasta["path"]))
    unique = []
    seen = set()
    for rel in relatives:
        key = str(rel)
        if key not in seen:
            seen.add(key)
            unique.append(rel)
    return unique


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    if not args.list and not args.stage:
        args.list = True
    root = Path(args.dest).expanduser().resolve() if args.dest else find_data(CODE)
    print(f"data_root\t{root}")
    print(f"params\t{PARAMS_SRC}\t{root / PARAMS_REL}")
    print(
        "generator\tpython pipelines/mapping_validation/build_mapping_evidence.py"
        "\twrites Phase 1 and mapping tables into the data root"
    )
    missing = 0
    for rel in yaml_relatives(root):
        dest = root / rel
        status = "present" if dest.is_file() else "generate_or_download"
        if not dest.is_file():
            missing += 1
        print(f"reference\t{rel}\t{status}\t{dest}")
    if args.stage:
        dest = root / PARAMS_REL
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(PARAMS_SRC.read_bytes())
        print(f"params_staged\t{dest}")
    return 0 if missing == 0 or args.stage else 0


if __name__ == "__main__":
    raise SystemExit(main())
