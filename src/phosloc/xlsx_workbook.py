#!/usr/bin/env python3
"""Stream original XLSX XML, including hidden sheets and sparse cells."""

from __future__ import annotations

import posixpath
import zipfile

from lxml import etree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class Workbook:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        self.strings: list[str] = []
        if "xl/sharedStrings.xml" in self.z.namelist():
            with self.z.open("xl/sharedStrings.xml") as handle:
                for _, element in ET.iterparse(handle, events=("end",), tag="{*}si"):
                    self.strings.append("".join(element.itertext()))
                    element.clear()
                    while element.getprevious() is not None:
                        del element.getparent()[0]
        rels = ET.fromstring(self.z.read("xl/_rels/workbook.xml.rels"))
        targets = {element.get("Id"): element.get("Target") for element in rels}
        root = ET.fromstring(self.z.read("xl/workbook.xml"))
        self.sheets = {}
        for sheet in root.findall("m:sheets/m:sheet", NS):
            target = targets[
                sheet.get(
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                )
            ]
            resolved = (
                target.lstrip("/")
                if target.startswith("/")
                else posixpath.normpath("xl/" + target)
            )
            self.sheets[sheet.get("name")] = (
                resolved,
                sheet.get("state", "visible"),
            )

    def rows(self, sheet):
        with self.z.open(self.sheets[sheet][0]) as handle:
            for _, element in ET.iterparse(handle, events=("end",), tag="{*}row"):
                values = []
                for cell in element:
                    if ET.QName(cell).localname != "c":
                        continue
                    reference = cell.get("r", "A1")
                    index = 0
                    for character in reference:
                        if not character.isalpha():
                            break
                        index = index * 26 + ord(character) - 64
                    while len(values) < index:
                        values.append(None)
                    value_node = cell.find("m:v", NS)
                    value = value_node.text if value_node is not None else None
                    if cell.get("t") == "s" and value is not None:
                        value = self.strings[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(cell.find("m:is", NS).itertext())
                    elif cell.get("t") == "b":
                        value = value == "1"
                    values[index - 1] = value
                yield int(element.get("r")), values
                element.clear()
                while element.getprevious() is not None:
                    del element.getparent()[0]

    def close(self) -> None:
        self.z.close()


def records(path, sheet, header=1):
    workbook = Workbook(path)
    header_row = None
    try:
        for row_number, values in workbook.rows(sheet):
            if row_number == header:
                header_row = [str(value or "") for value in values]
                continue
            if row_number > header and header_row:
                yield row_number, dict(zip(header_row, values))
    finally:
        workbook.close()
