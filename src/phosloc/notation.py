#!/usr/bin/env python3
"""Parse literature phosphopeptide notation into sequence, sites, and other mods."""

from __future__ import annotations

import re


def notation(text: str, kind: str) -> tuple[str, list[int], list[str]]:
    text = str(text or "").strip()
    seq = ""
    sites: list[int] = []
    other: list[str] = []
    if kind == "seed":
        text = text.replace("p", "")
    if kind in {"encoded", "seed"}:
        for character in text:
            if character.isalpha():
                seq += character.upper()
                if character == "s" and kind == "encoded":
                    sites.append(len(seq))
        return seq, sites, other
    if re.match(r"^[A-Z-]\.", text) and re.search(r"\.[A-Z-]$", text):
        text = text[2:-2]
    index = 0
    while index < len(text):
        character = text[index]
        if character.isalpha() and character.upper() == character:
            seq += character
            index += 1
            continue
        if character in "[(":
            end = "]" if character == "[" else ")"
            close = text.find(end, index)
            if close < 0:
                raise ValueError("Unclosed modification")
            mod = text[index + 1 : close]
            phospho = (
                mod == "UniMod:21"
                or mod in {"ph", "Phospho (STY)"}
                or (
                    seq
                    and seq[-1] in "STY"
                    and (
                        re.fullmatch(r"(167|181|243)(\.\d+)?", mod)
                        or re.fullmatch(r"\+?80(\.0+)?", mod)
                        or re.fullmatch(r"\+?79\.966\d*", mod)
                    )
                )
            )
            if phospho:
                sites.append(len(seq))
            else:
                normalized = (
                    format(float(mod), ".8g")
                    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", mod)
                    else mod
                )
                other.append(f"{len(seq)}:{normalized}")
            index = close + 1
            continue
        if character == "#":
            sites.append(len(seq))
        index += 1
    return seq, sites, other


def valid(seq: str, sites: list[int]) -> bool:
    return (
        bool(seq)
        and bool(sites)
        and all(1 <= site <= len(seq) and seq[site - 1] in "STY" for site in sites)
        and set(seq) <= set("ACDEFGHIKLMNPQRSTVWY")
    )
