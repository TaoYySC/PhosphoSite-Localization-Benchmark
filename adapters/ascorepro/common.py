#!/usr/bin/env python3
"""Shared helpers for the AScorePro benchmark adapter."""

from __future__ import annotations

import csv
import json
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
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_positions(value: str) -> tuple[int, ...]:
    positions = tuple(int(item) for item in value.split(";") if item)
    if len(positions) != len(set(positions)):
        raise ValueError(f"duplicate positions: {value}")
    return positions


def parse_other_modifications(value: str) -> list[tuple[int, str]]:
    if not value.strip():
        return []
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("other_modifications must be a JSON list")
    modifications: list[tuple[int, str]] = []
    for item in parsed:
        if isinstance(item, int):
            modifications.append((item, "Oxidation"))
        elif isinstance(item, dict):
            modifications.append((int(item["position"]), str(item["name"])))
        else:
            raise ValueError(f"unsupported modification record: {item!r}")
    return modifications


def annotated_sequence(
    sequence: str,
    phospho_sites: tuple[int, ...],
    other_modifications: list[tuple[int, str]],
) -> str:
    symbols: dict[int, list[str]] = {}
    for position, name in other_modifications:
        if not 1 <= position <= len(sequence):
            raise ValueError(f"modification position {position} outside peptide")
        definitions={"oxidation":("M","*"),"oxidation[m]":("M","*"),
            "carbamidomethyl":("C","@"),"carbamidomethyl[c]":("C","@"),
            "label:13c(6)15n(2)":("K","!"),"label:13c(6)15n(4)":("R","^")}
        if name.lower() not in definitions:
            raise ValueError(f"unsupported non-phospho modification: {name}")
        residue,symbol=definitions[name.lower()]
        if sequence[position - 1] != residue:
            raise ValueError(f"{name} at non-{residue} position {position}")
        symbols.setdefault(position, []).append(symbol)

    for position in phospho_sites:
        if not 1 <= position <= len(sequence):
            raise ValueError(f"phosphorylation position {position} outside peptide")
        if sequence[position - 1] not in "STY":
            raise ValueError(f"phosphorylation at non-STY position {position}")
        symbols.setdefault(position, []).append("#")

    body = "".join(
        amino_acid + "".join(symbols.get(position, []))
        for position, amino_acid in enumerate(sequence, 1)
    )
    return f"-.{body}.-"


def phospho_sites_from_annotated(value: str) -> tuple[int, ...]:
    pieces = value.split(".")
    body = pieces[1] if len(pieces) == 3 else value
    position = 0
    sites: list[int] = []
    for char in body:
        if char.isalpha():
            position += 1
        elif char == "#":
            if position == 0:
                raise ValueError(f"phospho symbol before sequence in {value!r}")
            sites.append(position)
        elif char not in "*@!^":
            raise ValueError(f"unknown annotation symbol {char!r} in {value!r}")
    if not sites:
        raise ValueError(f"no phosphosite in annotated peptide {value!r}")
    return tuple(sites)
