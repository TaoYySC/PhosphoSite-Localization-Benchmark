#!/usr/bin/env python3
"""Shared helpers for the PTMProphet benchmark adapter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable


PROTON_MASS = 1.007276466621
WATER_MASS = 18.010564684
PHOSPHO_MASS = 79.966331
OXIDATION_MASS = 15.994915

RESIDUE_MASSES = {
    "A": 71.037113805,
    "C": 103.009184505,
    "D": 115.026943065,
    "E": 129.042593135,
    "F": 147.068413945,
    "G": 57.021463735,
    "H": 137.058911875,
    "I": 113.084063975,
    "K": 128.094963015,
    "L": 113.084063975,
    "M": 131.040484645,
    "N": 114.042927470,
    "P": 97.052763875,
    "Q": 128.058577540,
    "R": 156.101111050,
    "S": 87.032028435,
    "T": 101.047678505,
    "V": 99.068413945,
    "W": 186.079312980,
    "Y": 163.063328575,
}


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
    if tuple(sorted(positions)) != positions:
        raise ValueError(f"positions are not sorted: {value}")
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


def nonphospho_deltas(sequence, other_modifications):
    definitions={"oxidation":("M",OXIDATION_MASS),"oxidation[m]":("M",OXIDATION_MASS),
        "carbamidomethyl":("C",57.021464),"carbamidomethyl[c]":("C",57.021464),
        "label:13c(6)15n(2)":("K",8.014199),"label:13c(6)15n(4)":("R",10.008269)}
    result={}
    for position,name in other_modifications:
        if name.lower() not in definitions:raise ValueError(f"unsupported non-phospho modification: {name}")
        residue,delta=definitions[name.lower()]
        if not 1<=position<=len(sequence) or sequence[position-1]!=residue:
            raise ValueError(f"{name} at invalid {residue} position {position}")
        if position in result:raise ValueError(f"conflicting modifications at {position}")
        result[position]=delta
    return result


def neutral_mass(
    sequence: str,
    phospho_sites: tuple[int, ...],
    other_modifications: list[tuple[int, str]],
) -> float:
    try:
        value = sum(RESIDUE_MASSES[aa] for aa in sequence) + WATER_MASS
    except KeyError as error:
        raise ValueError(f"unsupported residue: {error.args[0]}") from error
    value += len(phospho_sites) * PHOSPHO_MASS
    value += sum(nonphospho_deltas(sequence,other_modifications).values())
    return value


def modified_peptide(
    sequence: str,
    phospho_sites: tuple[int, ...],
    other_modifications: list[tuple[int, str]],
) -> str:
    phospho = set(phospho_sites)
    other = nonphospho_deltas(sequence,other_modifications)
    pieces = []
    for position, aa in enumerate(sequence, 1):
        pieces.append(aa)
        if position in phospho:
            pieces.append(f"[{RESIDUE_MASSES[aa] + PHOSPHO_MASS:.6f}]")
        if position in other:
            pieces.append(f"[{RESIDUE_MASSES[aa] + other[position]:.6f}]")
    return "".join(pieces)
