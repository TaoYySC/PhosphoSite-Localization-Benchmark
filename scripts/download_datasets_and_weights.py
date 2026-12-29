#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PRIDE = "https://ftp.pride.ebi.ac.uk/pride/data/archive"
SPRINGER_NBT2585 = "https://static-content.springer.com/esm/art%3A10.1038%2Fnbt.2585/MediaObjects"
SPRINGER_NMETH1638 = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-022-01638-5/MediaObjects"
DEEPFLR_MODEL = (
    "best__2deepchargeModelms2_bert_mediancos_2021-09-20-01-17-50-729399"
)
AUTORT_FILES = (
    "aa.tsv",
    "model.json",
    "model_0.h5",
    "model_1.h5",
    "model_2.h5",
    "model_3.h5",
    "model_4.h5",
    "model_5.h5",
    "model_6.h5",
    "model_7.h5",
    "model_8.h5",
    "model_9.h5",
    "readme.txt",
)
PDEEP3_SUFFIXES = (
    ".data-00000-of-00001",
    ".index",
    ".meta",
    ".tenname",
    ".varname",
)
PDEEP2_SUFFIXES = PDEEP3_SUFFIXES
SYNTHETIC_ARCHIVES = {
    "PXD000759": f"{PRIDE}/2014/08/PXD000759",
    "PXD004573": f"{PRIDE}/2017/06/PXD004573",
    "PXD006722": f"{PRIDE}/2018/03/PXD006722",
    "PXD007058": f"{PRIDE}/2019/09/PXD007058",
    "PXD008707": f"{PRIDE}/2018/04/PXD008707",
    "PXD013210": f"{PRIDE}/2019/07/PXD013210",
    "PXD014525": f"{PRIDE}/2020/05/PXD014525",
}
U2OS_PREFIX = "QE3_191209_OPL1025_FR_U2OS_TiOx_"
U2OS_RUNS = tuple(U2OS_PREFIX + letter for letter in "ABCDEFGHIJKL")
PXD031171_RUNS = ("ea06331", "ea06335", "ea06339")


@dataclass(frozen=True)
class Item:
    group: str
    name: str
    dest: str
    url: str
    unpack: str = ""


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


def parse_yaml_runs(path: Path) -> list[dict[str, str]]:
    runs: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line.startswith("  - run_id:"):
            if current:
                runs.append(current)
            current = {"run_id": line.split(":", 1)[1].strip()}
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("raw_file:"):
            current["raw_file"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("raw_path:"):
            current["raw_path"] = stripped.split(":", 1)[1].strip()
    if current:
        runs.append(current)
    return runs


def pride_url(archive: str, filename: str) -> str:
    return f"{archive}/{filename}"


def dataset_items(code: Path) -> list[Item]:
    items: list[Item] = []
    archive_000138 = f"{PRIDE}/2013/05/PXD000138"
    for index in range(1, 97):
        name = f"{index}.raw"
        items.append(Item("dataset", "PXD000138", f"data/PXD000138/{name}", pride_url(archive_000138, name)))
        phospho = f"phosphoRS_HCD_{index}.csv"
        items.append(
            Item("dataset", "PXD000138", f"data/PXD000138/{phospho}", pride_url(archive_000138, phospho))
        )
    items.extend(
        [
            Item(
                "dataset",
                "PXD000138",
                "data/PXD000138/009606_IPI_v3_72_with_P_Lib_062111.fasta",
                pride_url(archive_000138, "009606_IPI_v3_72_with_P_Lib_062111.fasta"),
            ),
            Item(
                "dataset",
                "PXD000138",
                "data/PXD000138/Andromeda_HCD_library.txt",
                pride_url(archive_000138, "Andromeda_HCD_library.txt"),
            ),
            Item(
                "dataset",
                "PXD000138",
                "data/PXD000138/41587_2013_BFnbt2585_MOESM13_ESM.xlsx",
                f"{SPRINGER_NBT2585}/41587_2013_BFnbt2585_MOESM13_ESM.xlsx",
            ),
        ]
    )

    archive_031171 = f"{PRIDE}/2022/10/PXD031171"
    for run in PXD031171_RUNS:
        items.append(
            Item(
                "dataset",
                "PXD031171",
                f"data/PXD031171/data/PXD031171/{run}.raw",
                pride_url(archive_031171, f"{run}.raw"),
            )
        )
        items.append(
            Item(
                "dataset",
                "PXD031171",
                f"data/PXD031171/data/PXD031171/{run}.mzIdentML",
                pride_url(archive_031171, f"{run}.mzIdentML"),
            )
        )
    items.extend(
        [
            Item(
                "dataset",
                "PXD031171",
                "data/PXD031171/reference/41592_2022_1638_MOESM4_ESM.xlsx",
                f"{SPRINGER_NMETH1638}/41592_2022_1638_MOESM4_ESM.xlsx",
            ),
            Item(
                "dataset",
                "PXD031171",
                "data/PXD031171/reference/41592_2022_1638_MOESM6_ESM.xlsx",
                f"{SPRINGER_NMETH1638}/41592_2022_1638_MOESM6_ESM.xlsx",
            ),
        ]
    )

    archive_023665 = f"{PRIDE}/2021/04/PXD023665"
    for run in U2OS_RUNS:
        name = f"{run}.raw"
        items.append(
            Item("dataset", "PXD023665", f"data/PXD023665/data/{name}", pride_url(archive_023665, name))
        )
    items.extend(
        [
            Item(
                "dataset",
                "PXD023665",
                "data/PXD023665/reference/MQ_txt_folder_U2OS.zip",
                pride_url(archive_023665, "MQ_txt_folder_U2OS.zip"),
            ),
            Item(
                "dataset",
                "PXD023665",
                "data/PXD023665/reference/Sample_labeling.xlsx",
                pride_url(archive_023665, "Sample_labeling.xlsx"),
            ),
            Item(
                "dataset",
                "PXD023665",
                "data/PXD023665/PXD023665-files.json",
                "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD023665/files?pageSize=200&page=0",
            ),
        ]
    )

    yaml_dir = code / "pipelines/prepare_data/synthetic_dda/datasets"
    for accession, archive in SYNTHETIC_ARCHIVES.items():
        for run in parse_yaml_runs(yaml_dir / f"{accession}.yaml"):
            raw_file = run["raw_file"]
            raw_path = run["raw_path"]
            if accession == "PXD004573":
                items.append(
                    Item(
                        "dataset",
                        accession,
                        raw_path,
                        pride_url(archive, raw_file + ".gz"),
                        unpack="gzip",
                    )
                )
                continue
            if accession == "PXD013210":
                items.append(
                    Item(
                        "dataset",
                        accession,
                        raw_path,
                        pride_url(archive, Path(raw_path).name),
                    )
                )
                items.append(
                    Item(
                        "dataset",
                        accession,
                        "data/PXD013210/raw/" + Path(raw_path).name + ".scan",
                        pride_url(archive, Path(raw_path).name + ".scan"),
                    )
                )
                items.append(
                    Item(
                        "dataset",
                        accession,
                        "data/PXD013210/raw/pride_mzml/" + raw_file,
                        pride_url(archive, raw_file),
                    )
                )
                continue
            items.append(Item("dataset", accession, raw_path, pride_url(archive, raw_file)))

    items.append(
        Item(
            "dataset",
            "PXD028601",
            "data/PXD028601/raw/Synthetic-DDA.raw",
            "https://download.iprox.cn/IPX0003513000/IPX0003513001/Synthetic-DDA.raw",
        )
    )
    items.extend(
        [
            Item(
                "dataset",
                "PXD004573",
                "data/PXD004573/raw/pride_dda/dda_iprophet.pep.xml",
                pride_url(SYNTHETIC_ARCHIVES["PXD004573"], "dda_iprophet.pep.xml"),
            ),
            Item(
                "dataset",
                "PXD006722",
                "data/PXD006722/ground_truth/original_supplementary/UniProt.P100.PeptideProbes.20161107.fasta",
                pride_url(SYNTHETIC_ARCHIVES["PXD006722"], "UniProt.P100.PeptideProbes.20161107.fasta"),
            ),
            Item(
                "dataset",
                "PXD008707",
                "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_searchdatabase.fasta",
                pride_url(SYNTHETIC_ARCHIVES["PXD008707"], "phosphodisplay_searchdatabase.fasta"),
            ),
            Item(
                "dataset",
                "PXD014525",
                "data/PXD014525/ground_truth/literature_round2/originals/SPT-Set-Non-quantified-PTM-Peptide-List-V04.xlsx",
                "https://media.jpt.com/Media/Documents/Layout_Sequences/SPT-Set-Non-quantified-PTM-Peptide-List-V04.xlsx",
            ),
        ]
    )
    return items


def weight_items() -> list[Item]:
    items = [
        Item(
            "weight",
            "DeepFLR",
            f"tools/DeepFLR/phosT/{DEEPFLR_MODEL}",
            f"https://github.com/lmsac/DeepFLR/releases/download/Model/{DEEPFLR_MODEL}",
        ),
        Item(
            "weight",
            "DeepFLR",
            "tools/DeepFLR/phosT/phosT_vocab",
            "https://raw.githubusercontent.com/lmsac/DeepFLR/main/phosT/phosT_vocab",
        ),
        Item(
            "weight",
            "PhosDetect",
            "tools/PhosSight/PhosSight-DDA/Script/PhosDetect/model/best_model.pth",
            "https://raw.githubusercontent.com/YiCITI/PhosSight/main/PhosSight-DDA/Script/PhosDetect/model/best_model.pth",
        ),
        Item(
            "weight",
            "DeepDIA",
            "tools/DeepDIA/data/models/charge2/epoch_035.hdf5",
            "https://raw.githubusercontent.com/lmsac/DeepDIA/master/data/models/charge2/epoch_035.hdf5",
        ),
        Item(
            "weight",
            "DeepDIA",
            "tools/DeepDIA/data/models/charge3/epoch_034.hdf5",
            "https://raw.githubusercontent.com/lmsac/DeepDIA/master/data/models/charge3/epoch_034.hdf5",
        ),
    ]
    autort_root = "tools/PhosSight/PhosSight-DDA/Script/AutoRT/models/ptm_base_model/phosphorylation_sty"
    for name in AUTORT_FILES:
        items.append(
            Item(
                "weight",
                "AutoRT",
                f"{autort_root}/{name}",
                f"https://raw.githubusercontent.com/bzhanglab/AutoRT/master/models/ptm_base_model/phosphorylation_sty/{name}",
            )
        )
    pdeep3_root = "tools/PhosSight/PhosSight-DDA/Script/pDeep3/PreTrainedPhosphoModel"
    for suffix in PDEEP3_SUFFIXES:
        name = "transfer-phos-wb-QE.ckpt" + suffix
        items.append(
            Item(
                "weight",
                "pDeep3",
                f"{pdeep3_root}/{name}",
                "https://raw.githubusercontent.com/YiCITI/PhosSight/main/PhosSight-DDA/Script/pDeep3/PreTrainedPhosphoModel/"
                + name,
            )
        )
    pdeep2_root = "tools/pDeep2_native/tf-models/model-180921-modloss"
    for suffix in PDEEP2_SUFFIXES:
        name = "pretrain-180921-modloss-transfer-AllMod.ckpt" + suffix
        items.append(
            Item(
                "weight",
                "pDeep2",
                f"{pdeep2_root}/{name}",
                "https://raw.githubusercontent.com/pFindStudio/pDeep/master/pDeep2/tf-models/model-180921-modloss/"
                + name,
            )
        )
    return items


def catalog(code: Path, group: str) -> list[Item]:
    items: list[Item] = []
    if group in {"all", "datasets"}:
        items.extend(dataset_items(code))
    if group in {"all", "weights"}:
        items.extend(weight_items())
    return items


def print_list(items: list[Item]) -> None:
    print("group\tname\tdestination\turl")
    counts: dict[str, int] = {}
    for item in items:
        print(f"{item.group}\t{item.name}\t{item.dest}\t{item.url}")
        counts[item.name] = counts.get(item.name, 0) + 1
    print(f"# files\t{len(items)}")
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
    raise RuntimeError(f"download failed: {url}: {last_error}")


def gunzip_to(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as reader, dest.open("wb") as writer:
        shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)


def write_u2os_checksums(data_root: Path) -> None:
    rows = ["File-Name\tFile-MD5Checksum\tFile-Size"]
    raw_dir = data_root / "data/PXD023665/data"
    for run in U2OS_RUNS:
        path = raw_dir / f"{run}.raw"
        digest = hashlib.md5()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        rows.append(f"{path.name}\t{digest.hexdigest()}\t{path.stat().st_size}")
    out = data_root / "data/PXD023665/data/PXD023665/PXD023665-checksum.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_pxd031171_manifests(data_root: Path) -> None:
    raw_rows = ["fileName\tfileType\tfileSizeBytes\turl"]
    ident_rows = ["fileName\tfileType\tfileSizeBytes\turl"]
    archive = f"{PRIDE}/2022/10/PXD031171"
    for run in PXD031171_RUNS:
        raw = data_root / f"data/PXD031171/data/PXD031171/{run}.raw"
        ident = data_root / f"data/PXD031171/data/PXD031171/{run}.mzIdentML"
        raw_rows.append(f"{run}.raw\tRAW\t{raw.stat().st_size}\t{archive}/{run}.raw")
        ident_rows.append(
            f"{run}.mzIdentML\tSEARCH\t{ident.stat().st_size}\t{archive}/{run}.mzIdentML"
        )
    (data_root / "data/PXD031171/PXD031171-raw-manifest.tsv").write_text(
        "\n".join(raw_rows) + "\n", encoding="utf-8"
    )
    (data_root / "data/PXD031171/PXD031171-mzIdentML-manifest.tsv").write_text(
        "\n".join(ident_rows) + "\n", encoding="utf-8"
    )


def wrap_deepflr_checkpoint(data_root: Path) -> None:
    official = data_root / "tools/DeepFLR/phosT" / DEEPFLR_MODEL
    dest = data_root / "results/PXD000138/pretrained_localization_benchmark_v1/deepflr/checkpoint.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    python = os.environ.get("DEEPFLR_PYTHON") or sys.executable
    code = (
        "import torch,sys\n"
        "from pathlib import Path\n"
        "src, dest = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "loaded = torch.load(src, map_location='cpu')\n"
        "if isinstance(loaded, dict) and 'model_state_dict' in loaded:\n"
        "    state = loaded['model_state_dict']\n"
        "elif hasattr(loaded, 'state_dict'):\n"
        "    state = loaded.state_dict()\n"
        "else:\n"
        "    raise TypeError(type(loaded))\n"
        "torch.save({'model_state_dict': state, 'metadata': {'source': str(src)}}, dest)\n"
    )
    import subprocess

    result = subprocess.run([python, "-c", code, str(official), str(dest)], check=False)
    if result.returncode != 0:
        print(
            "DeepFLR wrap skipped; set DEEPFLR_PYTHON and rerun --download --only weights",
            file=sys.stderr,
        )


def copy_u2os_reference(data_root: Path) -> None:
    src = data_root / "data/PXD023665/reference/MQ_txt_folder_U2OS.zip"
    dest = data_root / "figure5_real_dataset_flr/native_recovery/MQ_txt_folder_U2OS.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file() and (not dest.is_file() or dest.stat().st_size != src.stat().st_size):
        shutil.copy2(src, dest)


def download_items(items: list[Item], data_root: Path, force: bool) -> None:
    failed = []
    for index, item in enumerate(items, 1):
        dest = data_root / item.dest
        print(f"[{index}/{len(items)}] {item.dest}", flush=True)
        try:
            if dest.is_file() and dest.stat().st_size > 0 and not force:
                print("  skip existing", flush=True)
                continue
            if item.unpack == "gzip":
                gz_dest = dest.with_name(dest.name + ".gz")
                if force or not gz_dest.is_file():
                    download_file(item.url, gz_dest)
                gunzip_to(gz_dest, dest)
            else:
                download_file(item.url, dest)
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
    parser.add_argument("--only", choices=("all", "datasets", "weights"), default="all")
    parser.add_argument("--dest")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    code = find_code()
    items = catalog(code, args.only)
    if args.list or not args.download:
        print_list(items)
        return
    data_root = find_data(code, args.dest)
    data_root.mkdir(parents=True, exist_ok=True)
    download_items(items, data_root, args.force)
    if args.only in {"all", "datasets"}:
        if all((data_root / f"data/PXD023665/data/{run}.raw").is_file() for run in U2OS_RUNS):
            write_u2os_checksums(data_root)
            copy_u2os_reference(data_root)
        if all(
            (data_root / f"data/PXD031171/data/PXD031171/{run}.raw").is_file()
            and (data_root / f"data/PXD031171/data/PXD031171/{run}.mzIdentML").is_file()
            for run in PXD031171_RUNS
        ):
            write_pxd031171_manifests(data_root)
    if args.only in {"all", "weights"}:
        wrap_deepflr_checkpoint(data_root)


if __name__ == "__main__":
    main()
