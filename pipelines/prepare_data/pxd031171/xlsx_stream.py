#!/usr/bin/env python3
"""Minimal streaming XLSX reader used for large supplementary tables."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def column_index(reference: str) -> int:
    match = re.match(r"[A-Z]+", reference)
    if match is None:
        raise ValueError(f"invalid XLSX cell reference: {reference}")
    value = 0
    for character in match.group():
        value = value * 26 + ord(character) - 64
    return value - 1


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    path = "xl/sharedStrings.xml"
    if path not in archive.namelist():
        return []
    values: list[str] = []
    for _, element in ET.iterparse(archive.open(path), events=("end",)):
        if element.tag == SHEET_NS + "si":
            values.append("".join(node.text or "" for node in element.iter(SHEET_NS + "t")))
            element.clear()
    return values


def sheet_paths(archive: zipfile.ZipFile) -> dict[str, str]:
    workbook = ET.parse(archive.open("xl/workbook.xml")).getroot()
    relations = {
        relation.attrib["Id"]: relation.attrib["Target"]
        for relation in ET.parse(archive.open("xl/_rels/workbook.xml.rels")).getroot()
    }
    result = {}
    sheets = workbook.find(SHEET_NS + "sheets")
    for sheet in () if sheets is None else sheets:
        target = relations[sheet.attrib[REL_NS + "id"]].lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        result[sheet.attrib["name"]] = target
    return result


def iter_sheet_rows(path: Path, sheet_name: str):
    with zipfile.ZipFile(path) as archive:
        strings = shared_strings(archive)
        paths = sheet_paths(archive)
        if sheet_name not in paths:
            raise KeyError(f"sheet {sheet_name!r} not found in {path}")
        for _, row in ET.iterparse(archive.open(paths[sheet_name]), events=("end",)):
            if row.tag != SHEET_NS + "row":
                continue
            values: list[str] = []
            for cell in row.findall(SHEET_NS + "c"):
                index = column_index(cell.attrib["r"])
                while len(values) <= index:
                    values.append("")
                value_node = cell.find(SHEET_NS + "v")
                value = "" if value_node is None else value_node.text or ""
                cell_type = cell.attrib.get("t")
                if cell_type == "s" and value:
                    value = strings[int(value)]
                elif cell_type == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.iter(SHEET_NS + "t")
                    )
                values[index] = value
            yield values
            row.clear()
