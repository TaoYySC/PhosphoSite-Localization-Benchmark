"""Retrieve selected published MaxQuant ZIP members using checked HTTP ranges.

The PRIDE ZIP uses stored members; downloading its 1.1 GB allPeptides table is
unnecessary. ZIP CRCs and member sizes are verified, not a full-archive MD5.
"""

from __future__ import annotations

import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA

import argparse
import io
import json
import shutil
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = DATA
REFERENCE = ROOT / "data/PXD023665/reference"
URL = "https://ftp.pride.ebi.ac.uk/pride/data/archive/2021/04/PXD023665/MQ_txt_folder_U2OS.zip"
SIZE = 2001209686
MEMBERS = ("parameters.txt", "summary.txt", "experimentalDesignTemplate.txt", "msms.txt")


def open_range(start: int, end: int):
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    response = urllib.request.urlopen(request, timeout=180)
    expected = f"bytes {start}-{end}/{SIZE}"
    if response.status != 206 or response.headers.get("Content-Range") != expected:
        response.close()
        raise ValueError(f"server did not honor range {expected}")
    return response


def fetch(output: Path, members=MEMBERS, workers=12, chunk_bytes=8 * 1024 * 1024) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    tail_start = SIZE - 65536
    with open_range(tail_start, SIZE - 1) as response:
        tail = response.read()
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        infos = {info.filename: info for info in archive.infolist()}

    def one(name):
        info = infos[name]
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("this selective downloader requires stored ZIP members")
        offset = info.header_offset + tail_start
        with open_range(offset, offset + 29) as response:
            header = response.read()
        values = struct.unpack("<4s5H3I2H", header)
        if values[0] != b"PK\x03\x04":
            raise ValueError("invalid ZIP local header")
        start = offset + 30 + values[-2] + values[-1]
        final = output / name
        partial = output / (name + ".partial")
        if final.is_file():
            crc = 0
            with final.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if final.stat().st_size == info.file_size and crc == info.CRC:
                return {"member": name, "bytes": info.file_size, "crc32": f"{crc:08x}", "verified": True}
            raise ValueError(f"existing published member failed CRC: {final}")
        downloaded = partial.stat().st_size if partial.is_file() else 0
        if downloaded > info.file_size:
            raise ValueError(f"oversized partial file: {partial}")
        if downloaded < info.file_size:
            print(f"fetching {name}: {downloaded}/{info.file_size}", flush=True)
            chunks = output / (name + ".ranges")
            chunks.mkdir(exist_ok=True)
            segments = [(offset, min(offset + chunk_bytes, info.file_size))
                        for offset in range(downloaded, info.file_size, chunk_bytes)]

            def segment(bounds):
                left, right = bounds
                target = chunks / f"{left}-{right}.part"
                count = target.stat().st_size if target.is_file() else 0
                if count > right - left:
                    raise ValueError(f"oversized range file: {target}")
                for attempt in range(5):
                    if count == right - left:
                        return target
                    try:
                        with open_range(start + left + count, start + right - 1) as response:
                            with target.open("ab") as handle:
                                while block := response.read(256 * 1024):
                                    handle.write(block)
                                    count += len(block)
                        if count != right - left:
                            raise ValueError("short range response")
                    except (OSError, ValueError):
                        if attempt == 4:
                            raise
                        count = target.stat().st_size if target.is_file() else 0
                        time.sleep(attempt + 1)
                return target

            with ThreadPoolExecutor(max_workers=workers) as pool:
                paths = list(pool.map(segment, segments))
            assembled = output / (name + ".assembling")
            with assembled.open("wb") as handle:
                if downloaded:
                    with partial.open("rb") as source:
                        shutil.copyfileobj(source, handle, 8 * 1024 * 1024)
                for path in paths:
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, handle, 8 * 1024 * 1024)
            partial_to_check = assembled
        else:
            partial_to_check = partial
        crc = 0
        with partial_to_check.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                crc = zlib.crc32(block, crc)
        if partial_to_check.stat().st_size != info.file_size or crc != info.CRC:
            raise ValueError(f"incomplete or corrupted published member: {name}")
        partial_to_check.replace(final)
        print(f"verified {name}", flush=True)
        return {"member": name, "bytes": info.file_size, "crc32": f"{crc:08x}", "verified": True}

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, members))
    summary = {"url": URL, "archive_size": SIZE, "full_archive_md5_verified": False,
               "verification": "ZIP central-directory CRC32 and exact uncompressed size", "members": rows}
    (output / "source_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REFERENCE / "maxquant_U2OS")
    parser.add_argument("--members", nargs="+", default=MEMBERS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(fetch(args.output, args.members, args.workers), indent=2))
