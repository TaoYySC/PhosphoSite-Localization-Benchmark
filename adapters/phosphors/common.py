#!/usr/bin/env python3
"""Shared helpers for the phosphoRS benchmark adapter."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_positions(value: str) -> tuple[int, ...]:
    positions = tuple(int(item) for item in value.split(";") if item)
    if len(positions) != len(set(positions)):
        raise ValueError(f"duplicate positions: {value}")
    return positions


def parse_other_modifications(value: str) -> list[tuple[int, str]]:
    """Parse the current manifest representation of non-phospho modifications.

    The existing pilot uses a JSON list of integer methionine oxidation positions.
    Structured records are accepted so the manifest can evolve without changing the
    adapter interface.
    """

    if not value.strip():
        return []
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("other_modifications must be a JSON list")
    modifications: list[tuple[int, str]] = []
    for item in parsed:
        if isinstance(item, int):
            modifications.append((item, "Oxidation"))
            continue
        if not isinstance(item, dict):
            raise ValueError(f"unsupported modification record: {item!r}")
        position = int(item["position"])
        name = str(item["name"])
        modifications.append((position, name))
    return modifications


def scan_from_title(title: str) -> int | None:
    match = re.search(r"(?:^|\s)scan=(\d+)(?:\s|$|\])", title)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:^|\.)(\d+)\.\d+\.\d+(?:\s|$)", title)
    return int(match.group(1)) if match else None


def parse_isoform_sites(value: str) -> tuple[int, ...]:
    positions = tuple(int(match) for match in re.findall(r"[STY](\d+)", value))
    if not positions:
        raise ValueError(f"cannot parse phosphoRS isoform sites: {value!r}")
    return tuple(sorted(positions))
