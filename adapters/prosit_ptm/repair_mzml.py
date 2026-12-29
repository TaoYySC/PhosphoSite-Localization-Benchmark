#!/usr/bin/env python3
"""Blank the spectra of an mzML whose binary arrays cannot be decoded.

The PXD013210 formal mzML contains a download error message inside one m/z array. Spectra whose arrays fail to
decode (base64 / zlib / length check) are written with empty arrays. Spectrum ids (WIFF native ids) are replaced by
scan=<index + 1>, the numbering used in the MSFragger pepXML; all other bytes are copied unchanged. The list of
repaired spectra is written next to the output so the effect on the Figure 5 cohort can be checked.
"""
from __future__ import annotations

import base64
import mmap
import re
import sys
import zlib
from pathlib import Path

SPECTRUM = re.compile(rb'<spectrum [^>]*>.*?</spectrum>', re.S)
BINARY = re.compile(rb'<binaryDataArray encodedLength="(\d+)">(.*?)<binary>(.*?)</binary>', re.S)


def decodes(array_block: bytes, text: bytes, default_length: int) -> bool:
    try:
        raw = base64.b64decode(text, validate=True)
        if b'name="zlib compression"' in array_block:
            raw = zlib.decompress(raw)
        width = 8 if b'name="64-bit float"' in array_block else 4
        return len(raw) == width * default_length
    except Exception:
        return False


def blank(spectrum: bytes) -> bytes:
    spectrum = re.sub(rb'defaultArrayLength="\d+"', b'defaultArrayLength="0"', spectrum, count=1)
    spectrum = re.sub(rb'encodedLength="\d+"', b'encodedLength="0"', spectrum)
    return re.sub(rb'<binary>.*?</binary>', b'<binary></binary>', spectrum, flags=re.S)


def main(source: Path, target: Path) -> None:
    bad = []
    count = 0
    with source.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data, \
            target.open('wb') as out:
        cursor = 0
        for match in SPECTRUM.finditer(data):
            out.write(data[cursor:match.start()])
            spectrum = match.group(0)
            length = int(re.search(rb'defaultArrayLength="(\d+)"', spectrum).group(1))
            ok = length == 0 or all(decodes(m.group(2), m.group(3), length) for m in BINARY.finditer(spectrum))
            if not ok:
                identifier = re.search(rb'id="([^"]*)"', spectrum).group(1).decode()
                bad.append((count, identifier, length))
                spectrum = blank(spectrum)
            # MSFragger numbers spectra of non-Thermo mzML by position (scan = index + 1); give the spectrum that scan id
            spectrum = re.sub(rb'(<spectrum [^>]*?\bid=")[^"]*(")',
                              rb'\g<1>controllerType=0 controllerNumber=1 scan=%d\g<2>' % (count + 1), spectrum, count=1)
            out.write(spectrum)
            cursor = match.end()
            count += 1
        out.write(data[cursor:])
    report = target.with_suffix('.repaired.tsv')
    report.write_text('index\tid\tdefault_array_length\n' + ''.join(f'{i}\t{n}\t{l}\n' for i, n, l in bad))
    print(f'spectra {count} repaired {len(bad)}')
    for item in bad[:20]:
        print(item)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
