#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


FRAGPIPE_IMAGE = (
    "quay.io/biocontainers/fragpipe:24.0--hdfd78af_0@"
    "sha256:075b72f0aa577f5b5939b4890b897c6e72626e98ed1b5e7a79a6b3f8cb7f790e"
)
MONO_IMAGE = "mono:6.12.0.182"
TEMURIN_IMAGE = (
    "eclipse-temurin@"
    "sha256:377fe8e36a4b1530d9d52020069367ef44313fa891a82ae102b1016a6a3a72f5"
)
TEMURIN8_IMAGE = "eclipse-temurin:8-jre"
DOTNET_IMAGE = "mcr.microsoft.com/dotnet/sdk:8.0"


@dataclass(frozen=True)
class Item:
    group: str
    name: str
    dest: str
    url: str
    kind: str
    commit: str = ""
    unpack: str = ""
    sha256: str = ""
    size: int = 0


def find_code() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "src" / "phosloc").is_dir() and (parent / "adapters").is_dir():
            return parent
    raise RuntimeError("CODE root not found")


def find_data(code: Path, dest: str | None) -> Path:
    if dest:
        return Path(dest).expanduser().resolve()
    env = os.environ.get("PHOSLOC_DATA", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    candidates = [code.parent]
    if code.parent.is_dir():
        candidates.extend(sorted(path for path in code.parent.iterdir() if path.is_dir()))
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved != code and (resolved / "results").is_dir() and (
            (resolved / "tools").is_dir() or (resolved / "Figure1_Individual_Plots").is_dir()
        ):
            return resolved
    raise RuntimeError("Set --dest or PHOSLOC_DATA to the data project root")


def github_archive(repo: str, commit: str) -> str:
    return f"https://github.com/{repo}/archive/{commit}.tar.gz"


def catalog(only: str) -> list[Item]:
    items = [
        Item("code", "DeepFLR", "tools/DeepFLR", github_archive("lmsac/DeepFLR", "fda23f999094769e944a41ba386b24c742bccc8a"), "archive", "fda23f999094769e944a41ba386b24c742bccc8a", "strip"),
        Item("code", "PhosSight", "tools/PhosSight", github_archive("YiCITI/PhosSight", "9e58d1a7c9aa8a832a00ed041c7a238caa628f03"), "archive", "9e58d1a7c9aa8a832a00ed041c7a238caa628f03", "strip"),
        Item("code", "DeepDIA", "tools/DeepDIA", github_archive("lmsac/DeepDIA", "c5ad2aa50218fcdfd1d441714702e605fdb00bb3"), "archive", "c5ad2aa50218fcdfd1d441714702e605fdb00bb3", "strip"),
        Item("code", "DeepMS2-phospho", "tools/DeepMS2-phospho", github_archive("lmsac/DeepMS2-phospho", "8556f0f79418d2fc3728cd0679b4f52e38d24a21"), "archive", "8556f0f79418d2fc3728cd0679b4f52e38d24a21", "strip"),
        Item("code", "pDeep2", "tools/pDeep2_native", github_archive("pFindStudio/pDeep", "6b40caebefd27498cb8473a8abb59a653b359e7a"), "archive", "6b40caebefd27498cb8473a8abb59a653b359e7a", "pdeep2"),
        Item("code", "Oktoberfest", "tools/oktoberfest_paper_3e0ddcc", github_archive("wilhelm-lab/oktoberfest", "3e0ddcc58289dfc1addbf40dbf639569b3afece1"), "archive", "3e0ddcc58289dfc1addbf40dbf639569b3afece1", "strip"),
        Item("code", "MPToolkit", "tools/MPToolkit", github_archive("gygilab/MPToolkit", "d0991bc8837485500126ad963c61f868e180820d"), "archive", "d0991bc8837485500126ad963c61f868e180820d", "strip"),
        Item("code", "Philosopher", "tools/philosopher", github_archive("Nesvilab/philosopher", "40679550080261102e28d91cab37b7e461640287"), "archive", "40679550080261102e28d91cab37b7e461640287", "strip"),
        Item("code", "phosphoRS-cli", "tools/phosphoRS-cli", github_archive("lmsac/phosphoRS-cli", "a97455b1c3fd39d3bc6d07b2c61ed3ff80655f3d"), "archive", "a97455b1c3fd39d3bc6d07b2c61ed3ff80655f3d", "strip"),
        Item("binary", "ThermoRawFileParser", "tools/ThermoRawFileParser/ThermoRawFileParser1.4.5.zip", "https://github.com/Compomics/ThermoRawFileParser/releases/download/v1.4.5/ThermoRawFileParser1.4.5.zip", "file", unpack="thermo", sha256="be1f8fd6f85b20750d5f59c324f031882f911035ff4e93c4e98c9b2d73944b37", size=3597900),
        Item("binary", "LuciPHOr2", "tools/luciphor2/luciphor2_1.jar", "https://sourceforge.net/projects/luciphor2/files/luciphor2_1.jar/download", "file", sha256="c4aa1f6bcfe08c2d6d6a0eaa6f7d945f7b57cfb4b713a98c7501deb4c8578405", size=10081498),
        Item("docker", "FragPipe", FRAGPIPE_IMAGE, FRAGPIPE_IMAGE, "docker"),
        Item("docker", "Mono", MONO_IMAGE, MONO_IMAGE, "docker"),
        Item("docker", "Temurin", TEMURIN_IMAGE, TEMURIN_IMAGE, "docker"),
        Item("docker", "Temurin8", TEMURIN8_IMAGE, TEMURIN8_IMAGE, "docker"),
        Item("docker", "DotNetSDK", DOTNET_IMAGE, DOTNET_IMAGE, "docker"),
        Item("manual", "Andromeda", "tools/Andromeda/code_andromeda", "https://maxquant.org/maxquant/", "manual"),
        Item("manual", "IMP.PhosphoRS", "data/PhosSight/tools/phosphors-mono/IMP.PhosphoRS.dll", "https://ms.imp.ac.at/phosphors.html", "manual"),
        Item("manual", "MSFraggerKey", "MSFRAGGER_KEY", "https://msfragger.nesvilab.org/", "manual"),
    ]
    if only == "all":
        return items
    return [item for item in items if item.group == only]


def print_list(items: list[Item]) -> None:
    print("group\tname\tdestination\turl")
    counts: dict[str, int] = {}
    for item in items:
        print(f"{item.group}\t{item.name}\t{item.dest}\t{item.url}")
        counts[item.group] = counts.get(item.group, 0) + 1
    print(f"# items\t{len(items)}")
    for name, count in counts.items():
        print(f"# {name}\t{count}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, dest: Path, retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            headers = {"User-Agent": "phosloc-download/1.0"}
            existing = part.stat().st_size if part.exists() else 0
            if existing:
                headers["Range"] = f"bytes={existing}-"
            request = Request(url, headers=headers)
            with urlopen(request, timeout=180) as response:
                mode = "ab" if existing and response.status == 206 else "wb"
                if mode == "wb":
                    existing = 0
                with part.open(mode) as handle:
                    while True:
                        block = response.read(8 * 1024 * 1024)
                        if not block:
                            break
                        handle.write(block)
            part.replace(dest)
            return
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"{url}: {last_error}")


def marker_ready(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        return any(path.iterdir())
    return False


def extract_tar(archive: Path, dest: Path, unpack: str) -> None:
    tmp = dest.with_name(dest.name + ".extract")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(tmp)
    children = [path for path in tmp.iterdir() if path.name != "__MACOSX"]
    if unpack == "pdeep2":
        source = children[0] / "pDeep2" if len(children) == 1 else tmp / "pDeep2"
        if not source.is_dir():
            raise RuntimeError(f"pDeep2 directory missing in {archive}")
    elif unpack == "strip" and len(children) == 1 and children[0].is_dir():
        source = children[0]
    else:
        source = tmp
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)


def unpack_thermo(archive: Path, data_root: Path) -> None:
    dest = data_root / "tools/ThermoRawFileParser/v1.4.5"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(dest)


def pull_image(image: str) -> None:
    subprocess.run(["docker", "pull", image], check=True)


def download_items(items: list[Item], data_root: Path, force: bool) -> None:
    failed = []
    for index, item in enumerate(items, 1):
        print(f"[{index}/{len(items)}] {item.dest}", flush=True)
        try:
            if item.kind == "manual":
                print(f"  manual {item.url}", flush=True)
                continue
            if item.kind == "docker":
                pull_image(item.url)
                print("  ok docker", flush=True)
                continue
            dest = data_root / item.dest
            if item.kind == "archive":
                if marker_ready(dest) and not force:
                    print("  skip existing", flush=True)
                    continue
                archive = data_root / "tools/.download_cache" / f"{item.name}.tar.gz"
                download_file(item.url, archive)
                extract_tar(archive, dest, item.unpack)
                print(f"  ok {dest}", flush=True)
                continue
            if dest.is_file() and dest.stat().st_size > 0 and not force:
                print("  skip existing", flush=True)
            else:
                download_file(item.url, dest)
            if item.sha256:
                digest = sha256_file(dest)
                if digest != item.sha256:
                    raise RuntimeError(f"sha256 mismatch {digest}")
            if item.size and dest.stat().st_size != item.size:
                raise RuntimeError(f"size mismatch {dest.stat().st_size}")
            if item.unpack == "thermo":
                unpack_thermo(dest, data_root)
            print(f"  ok {dest.stat().st_size} {sha256_file(dest)}", flush=True)
        except Exception as error:
            failed.append((item.dest, str(error)))
            print(f"  failed {error}", flush=True)
    if failed:
        for dest, message in failed:
            print(f"FAILED\t{dest}\t{message}", file=sys.stderr)
        raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--only", choices=("all", "code", "binary", "docker", "manual"), default="all")
    parser.add_argument("--dest")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    code = find_code()
    items = catalog(args.only)
    if args.list or not args.download:
        print_list(items)
        return
    data_root = find_data(code, args.dest)
    data_root.mkdir(parents=True, exist_ok=True)
    download_items(items, data_root, args.force)


if __name__ == "__main__":
    main()
