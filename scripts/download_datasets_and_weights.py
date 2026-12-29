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
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PRIDE = "https://ftp.pride.ebi.ac.uk/pride/data/archive"
PRIDE_API = "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/{accession}/files"
SPRINGER_NBT2585 = "https://static-content.springer.com/esm/art%3A10.1038%2Fnbt.2585/MediaObjects"
SPRINGER_NMETH1638 = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-022-01638-5/MediaObjects"
SPRINGER_NBT3908 = "https://static-content.springer.com/esm/art%3A10.1038%2Fnbt.3908/MediaObjects"
SPRINGER_NMETH4643 = "https://static-content.springer.com/esm/art%3A10.1038%2Fnmeth.4643/MediaObjects"
SPRINGER_NBT4150 = "https://static-content.springer.com/esm/art%3A10.1038%2Fnbt.4150/MediaObjects"
SPRINGER_NCOMMS2021 = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-021-26979-1/MediaObjects"
SPRINGER_NCOMMS2024 = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-51274-0/MediaObjects"
IPROX = "https://download.iprox.cn/IPX0003513000/IPX0003513001"
DEEPFLR_MODEL = (
    "best__2deepchargeModelms2_bert_mediancos_2021-09-20-01-17-50-729399"
)
DEEPFLR_COMMIT = "fda23f999094769e944a41ba386b24c742bccc8a"
PHOSSIGHT_COMMIT = "9e58d1a7c9aa8a832a00ed041c7a238caa628f03"
DEEPDIA_COMMIT = "c5ad2aa50218fcdfd1d441714702e605fdb00bb3"
AUTORT_COMMIT = "05ef0145cbd1c28a1aeaa375f5d84b14afb7b917"
PDEEP2_COMMIT = "6b40caebefd27498cb8473a8abb59a653b359e7a"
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
PXD031171_ALL_RUNS = (
    "ea06329",
    "ea06330",
    "ea06331",
    "ea06333",
    "ea06334",
    "ea06335",
    "ea06337",
    "ea06338",
    "ea06339",
    "ea06341",
    "ea06342",
    "ea06343",
    "ea06345",
    "ea06346",
    "ea06347",
    "ea06349",
    "ea06350",
    "ea06351",
)
PXD007058_TXT_ZIPS = (
    "pool1_HCDOT_rep1_txt.zip",
    "pool1_HCDOT_rep2_txt.zip",
    "pool2_HCDOT_rep1_txt.zip",
    "pool2_HCDOT_rep2_txt.zip",
    "pool3_HCDOT_rep1_txt.zip",
    "pool3_HCDOT_rep2_txt.zip",
    "pool4_HCDOTrep1_txt.zip",
    "pool4_HCDOT_rep2_txt.zip",
    "pool5_HCDOT_rep1_txt.zip",
    "pool5_HCDOT_rep2_txt.zip",
)
PRIDE_INVENTORY_ACCESSIONS = (
    "PXD000138",
    "PXD031171",
    "PXD023665",
    "PXD000759",
    "PXD004573",
    "PXD006722",
    "PXD007058",
    "PXD008707",
    "PXD013210",
    "PXD014525",
    "PXD032908",
)
INVENTORY_HEADER = (
    "accession\tfilename\tfile_type\trepository\tfile_size\tchecksum\t"
    "download_url\trepository_file_id"
)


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
            Item(
                "dataset",
                "PXD000138",
                "data/PXD000138/F052199.xml",
                pride_url(archive_000138, "F052199.xml"),
            ),
        ]
    )

    archive_031171 = f"{PRIDE}/2022/10/PXD031171"
    for run in PXD031171_ALL_RUNS:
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
            f"{IPROX}/Synthetic-DDA.raw",
        )
    )
    items.extend(public_source_items(code))
    return items


def public_source_items(code: Path) -> list[Item]:
    items = [
        Item(
            "dataset",
            "PXD004573",
            "data/PXD004573/raw/pride_dda/dda_iprophet.pep.xml",
            pride_url(SYNTHETIC_ARCHIVES["PXD004573"], "dda_iprophet.pep.xml"),
        ),
        Item(
            "dataset",
            "PXD004573",
            "data/PXD004573/ground_truth/original_supplementary/41587_2017_BFnbt3908_MOESM3_ESM.txt",
            f"{SPRINGER_NBT3908}/41587_2017_BFnbt3908_MOESM3_ESM.txt",
        ),
        Item(
            "dataset",
            "PXD006722",
            "data/PXD006722/ground_truth/original_supplementary/UniProt.P100.PeptideProbes.20161107.fasta",
            pride_url(SYNTHETIC_ARCHIVES["PXD006722"], "UniProt.P100.PeptideProbes.20161107.fasta"),
        ),
        Item(
            "dataset",
            "PXD006722",
            "data/PXD006722/ground_truth/original_supplementary/HEK293T_SyntheticPhospho_LibraryPrecursors.tsv",
            pride_url(SYNTHETIC_ARCHIVES["PXD006722"], "HEK293T_SyntheticPhospho_LibraryPrecursors.tsv"),
        ),
        Item(
            "dataset",
            "PXD006722",
            "data/PXD006722/ground_truth/original_supplementary/41592_2018_BFnmeth4643_MOESM3_ESM.xlsx",
            f"{SPRINGER_NMETH4643}/41592_2018_BFnmeth4643_MOESM3_ESM.xlsx",
        ),
        Item(
            "dataset",
            "PXD000759",
            "data/PXD000759/metadata/sdrf.tsv",
            pride_url(SYNTHETIC_ARCHIVES["PXD000759"], "sdrf.tsv"),
        ),
        Item(
            "dataset",
            "PXD008707",
            "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_searchdatabase.fasta",
            pride_url(SYNTHETIC_ARCHIVES["PXD008707"], "phosphodisplay_searchdatabase.fasta"),
        ),
        Item(
            "dataset",
            "PXD008707",
            "data/PXD008707/ground_truth/original_supplementary/41587_2018_BFnbt4150_MOESM55_ESM.xlsx",
            f"{SPRINGER_NBT4150}/41587_2018_BFnbt4150_MOESM55_ESM.xlsx",
        ),
        Item(
            "dataset",
            "PXD008707",
            "data/PXD008707/raw/phosphodisplay_txt.zip",
            pride_url(SYNTHETIC_ARCHIVES["PXD008707"], "phosphodisplay_txt.zip"),
            unpack="phosphodisplay_txt",
        ),
        Item(
            "dataset",
            "PXD013210",
            "data/PXD013210/ground_truth/original_supplementary/pr9b00205_si_004.xlsx",
            "https://ndownloader.figshare.com/files/16435529",
        ),
        Item(
            "dataset",
            "PXD013210",
            "data/PXD013210/ground_truth/original_supplementary/pr9b00205_si_003.xlsx",
            "https://ndownloader.figshare.com/files/16435526",
        ),
        Item(
            "dataset",
            "PXD013210",
            "data/PXD013210/raw/search_result.zip",
            pride_url(SYNTHETIC_ARCHIVES["PXD013210"], "search_result.zip"),
            unpack="pxd013210_search",
        ),
        Item(
            "dataset",
            "PXD014525",
            "data/PXD014525/ground_truth/literature_round2/originals/SPT-Set-Non-quantified-PTM-Peptide-List-V04.xlsx",
            "https://media.jpt.com/Media/Documents/Layout_Sequences/SPT-Set-Non-quantified-PTM-Peptide-List-V04.xlsx",
        ),
        Item(
            "dataset",
            "PXD014525",
            "data/PXD014525/ground_truth/literature_round2/originals/msp1ldat.pdf",
            "https://www.sigmaaldrich.com/deepweb/assets/sigmaaldrich/product/documents/667/702/msp1ldat.pdf",
        ),
        Item(
            "dataset",
            "PXD014525",
            "data/PXD014525/ground_truth/literature_round2/originals/41467_2024_51274_MOESM3_ESM.xlsx",
            f"{SPRINGER_NCOMMS2024}/41467_2024_51274_MOESM3_ESM.xlsx",
        ),
        Item(
            "dataset",
            "PXD028601",
            "data/PXD028601/raw/Synthetic-DDA-MQSearchResult.zip",
            f"{IPROX}/Synthetic-DDA-MQSearchResult.zip",
            unpack="pxd028601_mq",
        ),
        Item(
            "dataset",
            "PXD028601",
            "data/PXD028601/raw/Fasta-Syn7Phospep-20210108.fasta",
            f"{IPROX}/Fasta-Syn7Phospep-20210108.fasta",
        ),
        Item(
            "dataset",
            "PXD028601",
            "data/PXD028601/ground_truth/original_supplementary/41467_2021_26979_MOESM8_ESM.zip",
            f"{SPRINGER_NCOMMS2021}/41467_2021_26979_MOESM8_ESM.zip",
            unpack="pxd028601_figure2b",
        ),
        Item(
            "dataset",
            "PXD007058",
            "data/PXD007058/ground_truth/original_supplementary/pr9b00205_si_003.xlsx",
            "https://ndownloader.figshare.com/files/16435526",
        ),
    ]
    yaml_dir = code / "pipelines/prepare_data/synthetic_dda/datasets"
    archive_032908 = f"{PRIDE}/2022/10/PXD032908"
    for run in parse_yaml_runs(yaml_dir / "PXD000759.yaml"):
        pin = f"PXD000759.{run['run_id']}.pin"
        items.append(
            Item(
                "dataset",
                "PXD032908",
                f"data/PXD000759/ground_truth/repository_audit/sources/PXD032908/{pin}",
                pride_url(archive_032908, pin),
            )
        )
    items.append(
        Item(
            "dataset",
            "PXD032908",
            "data/PXD000759/search_results/PXD000759.mokapot.psms.txt",
            pride_url(archive_032908, "PXD000759.mokapot.psms.txt"),
        )
    )
    for name in PXD007058_TXT_ZIPS:
        items.append(
            Item(
                "dataset",
                "PXD007058",
                f"data/PXD007058/ground_truth/literature_round2/originals/{name}",
                pride_url(SYNTHETIC_ARCHIVES["PXD007058"], name),
            )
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
            f"https://raw.githubusercontent.com/lmsac/DeepFLR/{DEEPFLR_COMMIT}/phosT/phosT_vocab",
        ),
        Item(
            "weight",
            "PhosDetect",
            "tools/PhosSight/PhosSight-DDA/Script/PhosDetect/model/best_model.pth",
            f"https://raw.githubusercontent.com/YiCITI/PhosSight/{PHOSSIGHT_COMMIT}/PhosSight-DDA/Script/PhosDetect/model/best_model.pth",
        ),
        Item(
            "weight",
            "DeepDIA",
            "tools/DeepDIA/data/models/charge2/epoch_035.hdf5",
            f"https://raw.githubusercontent.com/lmsac/DeepDIA/{DEEPDIA_COMMIT}/data/models/charge2/epoch_035.hdf5",
        ),
        Item(
            "weight",
            "DeepDIA",
            "tools/DeepDIA/data/models/charge3/epoch_034.hdf5",
            f"https://raw.githubusercontent.com/lmsac/DeepDIA/{DEEPDIA_COMMIT}/data/models/charge3/epoch_034.hdf5",
        ),
    ]
    autort_root = "tools/PhosSight/PhosSight-DDA/Script/AutoRT/models/ptm_base_model/phosphorylation_sty"
    for name in AUTORT_FILES:
        items.append(
            Item(
                "weight",
                "AutoRT",
                f"{autort_root}/{name}",
                f"https://raw.githubusercontent.com/bzhanglab/AutoRT/{AUTORT_COMMIT}/models/ptm_base_model/phosphorylation_sty/{name}",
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
                f"https://raw.githubusercontent.com/YiCITI/PhosSight/{PHOSSIGHT_COMMIT}/PhosSight-DDA/Script/pDeep3/PreTrainedPhosphoModel/"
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
                f"https://raw.githubusercontent.com/pFindStudio/pDeep/{PDEEP2_COMMIT}/pDeep2/tf-models/model-180921-modloss/"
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


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_local_files(data_root: Path, accession: str) -> dict[str, Path]:
    roots = [data_root / "data" / accession]
    if accession == "PXD032908":
        roots.append(data_root / "data/PXD000759/ground_truth/repository_audit/sources/PXD032908")
        roots.append(data_root / "data/PXD000759/search_results")
    index: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.name not in index:
                index[path.name] = path
    return index


def candidate_urls(url: str) -> list[str]:
    urls = [url]
    if url.startswith("https://ftp.pride.ebi.ac.uk/"):
        urls = ["ftp://" + url[len("https://") :], url]
    return urls


def download_file(url: str, dest: Path, retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error = None
    for attempt in range(1, retries + 1):
        for candidate in candidate_urls(url):
            try:
                headers = {"User-Agent": "phosloc-download/1.0"}
                existing = part.stat().st_size if part.exists() else 0
                if existing and candidate.startswith("http"):
                    headers["Range"] = f"bytes={existing}-"
                request = Request(candidate, headers=headers)
                with urlopen(request, timeout=180) as response:
                    mode = "ab" if existing and getattr(response, "status", 200) == 206 else "wb"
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


def fetch_json(url: str) -> object:
    request = Request(url, headers={"User-Agent": "phosloc-download/1.0"})
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def gunzip_to(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as reader, dest.open("wb") as writer:
        shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)


def copy_if_needed(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dest)


def extract_zip_member(archive: Path, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
        match = member if member in names else next(
            (name for name in names if name.rstrip("/").endswith(member.rstrip("/"))),
            None,
        )
        if match is None:
            raise FileNotFoundError(f"{member} missing from {archive}")
        info = handle.getinfo(match)
        if dest.is_file() and dest.stat().st_size == info.file_size:
            return
        with handle.open(match) as reader, dest.open("wb") as writer:
            shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)


def unpack_item(item: Item, data_root: Path) -> None:
    dest = data_root / item.dest
    if item.unpack == "phosphodisplay_txt":
        members = {
            "txt/parameters.txt": [
                data_root
                / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members/parameters.txt",
                data_root
                / "tools/synthetic_dda_mapping_validation/resolution_round4/originals/PXD008707/txt/parameters.txt",
            ],
            "txt/summary.txt": [
                data_root
                / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members/summary.txt",
                data_root
                / "tools/synthetic_dda_mapping_validation/resolution_round4/originals/PXD008707/txt/summary.txt",
            ],
            "txt/msms.txt": [
                data_root
                / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members/msms.txt",
                data_root
                / "tools/synthetic_dda_mapping_validation/resolution_round4/originals/PXD008707/txt/msms.txt",
            ],
        }
        source = dest if dest.is_file() else None
        if source is None:
            for member, paths in members.items():
                present = next((path for path in paths if path.is_file()), None)
                if present is None:
                    raise FileNotFoundError(
                        f"phosphodisplay_txt.zip is missing and {member} is incomplete"
                    )
                for path in paths:
                    copy_if_needed(present, path)
            return
        for member, paths in members.items():
            extract_zip_member(source, member, paths[0])
            for extra in paths[1:]:
                copy_if_needed(paths[0], extra)
        return
    if item.unpack == "pxd013210_search":
        wanted_dir = data_root / "data/PXD013210/raw/xtandem"
        mapping_dir = (
            data_root
            / "tools/synthetic_dda_mapping_validation/resolution_round4/originals/PXD013210/xtandem"
        )
        literature_dir = (
            data_root
            / "data/PXD013210/ground_truth/literature_round2/originals/selected_search_result_members/xtandem"
        )
        existing = [
            path
            for path in (wanted_dir, mapping_dir, literature_dir)
            if (path / "TTB20160722_ISBHJOMXX001872_r01.pep.xml").is_file()
        ]
        if dest.is_file():
            with zipfile.ZipFile(dest) as handle:
                members = [
                    name
                    for name in handle.namelist()
                    if name.startswith("xtandem/") and name.endswith(".pep.xml") and Path(name).name != "interact-prob.pep.xml"
                ]
            for member in members:
                name = Path(member).name
                extract_zip_member(dest, member, wanted_dir / name)
                copy_if_needed(wanted_dir / name, mapping_dir / name)
                copy_if_needed(wanted_dir / name, literature_dir / name)
            return
        if existing:
            source_dir = existing[0]
            for path in sorted(source_dir.glob("*.pep.xml")):
                copy_if_needed(path, wanted_dir / path.name)
                copy_if_needed(path, mapping_dir / path.name)
                copy_if_needed(path, literature_dir / path.name)
            return
        raise FileNotFoundError("search_result.zip is missing and xtandem pep.xml members are incomplete")
    if item.unpack == "pxd028601_mq":
        extracted = (
            data_root
            / "tools/synthetic_dda_mapping_validation/resolution_round5/originals/PXD028601/extracted/msms.txt"
        )
        mapping_zip = (
            data_root
            / "tools/synthetic_dda_mapping_validation/resolution_round5/originals/PXD028601/Synthetic-DDA-MQSearchResult.zip"
        )
        data_copy = data_root / "data/PXD028601/search/msms.txt"
        if not dest.is_file() and mapping_zip.is_file():
            copy_if_needed(mapping_zip, dest)
        if dest.is_file():
            extract_zip_member(dest, "msms.txt", data_copy)
            copy_if_needed(data_copy, extracted)
            copy_if_needed(
                dest,
                data_root
                / "tools/synthetic_dda_mapping_validation/resolution_round5/originals/PXD028601/Synthetic-DDA-MQSearchResult.zip",
            )
            return
        if extracted.is_file():
            copy_if_needed(extracted, data_copy)
            return
        raise FileNotFoundError("Synthetic-DDA-MQSearchResult.zip is missing")
    if item.unpack == "pxd028601_figure2b":
        figure = data_root / "data/PXD028601/ground_truth/original_supplementary/Figure_2b.txt"
        if dest.is_file():
            extract_zip_member(dest, "Source Data_new/Figure_2b.txt", figure)
            return
        if figure.is_file():
            return
        raise FileNotFoundError("MOESM8 zip is missing and Figure_2b.txt is absent")


def unpack_public_sources(items: list[Item], data_root: Path) -> None:
    fasta_src = data_root / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_searchdatabase.fasta"
    fasta_alt = data_root / "data/PXD008707/ground_truth/original_supplementary/phosphodisplay_searchdatabase.fasta"
    if fasta_src.is_file():
        copy_if_needed(fasta_src, fasta_alt)
    for item in items:
        if item.unpack and item.unpack != "gzip":
            unpack_item(item, data_root)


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
    for run in PXD031171_ALL_RUNS:
        raw = data_root / f"data/PXD031171/data/PXD031171/{run}.raw"
        ident = data_root / f"data/PXD031171/data/PXD031171/{run}.mzIdentML"
        if not raw.is_file() or not ident.is_file():
            continue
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


def pride_public_url(record: dict) -> str:
    for location in record.get("publicFileLocations") or []:
        value = str(location.get("value") or "")
        if value.startswith("ftp://ftp.pride.ebi.ac.uk/"):
            return "https://" + value[len("ftp://") :]
        if value.startswith("https://"):
            return value
    return ""


def write_pride_inventory(data_root: Path, accession: str) -> Path:
    rows = [INVENTORY_HEADER]
    local_files = index_local_files(data_root, accession)
    page = 0
    while True:
        payload = fetch_json(f"{PRIDE_API.format(accession=accession)}?pageSize=100&page={page}")
        if not isinstance(payload, list) or not payload:
            break
        for record in payload:
            category = record.get("fileCategory") or {}
            file_type = str(category.get("value") or category.get("name") or "UNKNOWN")
            filename = str(record.get("fileName") or "")
            checksum = str(record.get("checksum") or "").strip() or "UNKNOWN"
            size = str(record.get("fileSizeBytes") or "UNKNOWN")
            local = local_files.get(filename)
            if local is not None:
                size = str(local.stat().st_size)
                needed = filename.endswith((".mzML", ".txt.zip", ".pin", ".pep.xml"))
                if checksum in {"", "UNKNOWN"} and needed:
                    checksum = sha1_file(local)
            rows.append(
                "\t".join(
                    [
                        accession,
                        filename,
                        file_type,
                        "PRIDE",
                        size,
                        checksum,
                        pride_public_url(record),
                        str(record.get("accession") or ""),
                    ]
                )
            )
        page += 1
        if page > 200:
            raise RuntimeError(f"PRIDE inventory pagination overflow for {accession}")
    if accession == "PXD032908":
        dest = data_root / "data/PXD000759/ground_truth/repository_audit/PXD032908_repository_files.complete.tsv"
    else:
        dest = data_root / f"data/{accession}/metadata/repository_files.complete.tsv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dest


def write_iprox_inventory(data_root: Path) -> Path:
    names = (
        "Synthetic-DDA.raw",
        "Synthetic-DDA-MQSearchResult.zip",
        "Fasta-Syn7Phospep-20210108.fasta",
        "Synthetic-Library-Syn7Phospep_DDALib.blib",
    )
    rows = [INVENTORY_HEADER]
    for name in names:
        dest = {
            "Synthetic-DDA.raw": data_root / "data/PXD028601/raw/Synthetic-DDA.raw",
            "Synthetic-DDA-MQSearchResult.zip": data_root / "data/PXD028601/raw/Synthetic-DDA-MQSearchResult.zip",
            "Fasta-Syn7Phospep-20210108.fasta": data_root / "data/PXD028601/raw/Fasta-Syn7Phospep-20210108.fasta",
            "Synthetic-Library-Syn7Phospep_DDALib.blib": data_root
            / "data/PXD028601/raw/Synthetic-Library-Syn7Phospep_DDALib.blib",
        }[name]
        size = str(dest.stat().st_size) if dest.is_file() else "UNKNOWN"
        checksum = sha1_file(dest) if dest.is_file() else "UNKNOWN"
        file_type = "RAW" if name.endswith(".raw") else "OTHER"
        rows.append(
            "\t".join(
                [
                    "PXD028601",
                    name,
                    file_type,
                    "iProX",
                    size,
                    checksum,
                    f"{IPROX}/{name}",
                    "IPX0003513000",
                ]
            )
        )
    dest = data_root / "data/PXD028601/metadata/repository_files.complete.tsv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dest


def previous_checksums(data_root: Path) -> dict[str, tuple[str, str]]:
    path = data_root / "download_checksums.tsv"
    previous: dict[str, tuple[str, str]] = {}
    if not path.is_file():
        return previous
    with path.open(encoding="utf-8") as handle:
        header = handle.readline()
        if "sha256" not in header:
            return previous
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            previous[parts[2]] = (parts[4], parts[5])
    return previous


def write_download_checksums(items: list[Item], data_root: Path) -> Path:
    rows = ["group\tname\tdestination\turl\tbytes\tsha256\tstatus"]
    print("writing download checksums", flush=True)
    previous = previous_checksums(data_root)
    extras = [
        data_root / "data/PXD008707/ground_truth/literature_round2/originals/phosphodisplay_txt_members/msms.txt",
        data_root / "data/PXD013210/raw/xtandem/TTB20160722_ISBHJOMXX001872_r01.pep.xml",
        data_root / "data/PXD028601/ground_truth/original_supplementary/Figure_2b.txt",
        data_root / "data/PXD028601/search/msms.txt",
        data_root / "data/PXD008707/ground_truth/original_supplementary/phosphodisplay_searchdatabase.fasta",
    ]
    for item in items:
        path = data_root / item.dest
        if path.is_file():
            size = str(path.stat().st_size)
            cached = previous.get(item.dest)
            digest = cached[1] if cached and cached[0] == size and cached[1] else sha256_file(path)
            rows.append(
                f"{item.group}\t{item.name}\t{item.dest}\t{item.url}\t{size}\t{digest}\tpresent"
            )
        else:
            rows.append(f"{item.group}\t{item.name}\t{item.dest}\t{item.url}\t\t\tmissing")
    for path in extras:
        if path.is_file():
            rel = str(path.relative_to(data_root))
            size = str(path.stat().st_size)
            cached = previous.get(rel)
            digest = cached[1] if cached and cached[0] == size and cached[1] else sha256_file(path)
            rows.append(
                f"unpacked\t{path.name}\t{rel}\t\t{size}\t{digest}\tpresent"
            )
    dest = data_root / "download_checksums.tsv"
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dest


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


def download_items(items: list[Item], data_root: Path, force: bool) -> list[tuple[str, str]]:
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
    return failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--write-manifests", action="store_true")
    parser.add_argument("--only", choices=("all", "datasets", "weights"), default="all")
    parser.add_argument("--dest")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_dataset_manifests(data_root: Path, items: list[Item]) -> None:
    unpack_public_sources(items, data_root)
    if all((data_root / f"data/PXD023665/data/{run}.raw").is_file() for run in U2OS_RUNS):
        write_u2os_checksums(data_root)
        copy_u2os_reference(data_root)
    if any(
        (data_root / f"data/PXD031171/data/PXD031171/{run}.raw").is_file()
        for run in PXD031171_ALL_RUNS
    ):
        write_pxd031171_manifests(data_root)
    for accession in PRIDE_INVENTORY_ACCESSIONS:
        path = write_pride_inventory(data_root, accession)
        print(f"inventory\t{path}", flush=True)
    path = write_iprox_inventory(data_root)
    print(f"inventory\t{path}", flush=True)
    checksums = write_download_checksums(items, data_root)
    print(f"checksums\t{checksums}", flush=True)


def main() -> None:
    args = parse_args()
    code = find_code()
    items = catalog(code, args.only)
    if args.list or not (args.download or args.write_manifests):
        print_list(items)
        return
    data_root = find_data(code, args.dest)
    data_root.mkdir(parents=True, exist_ok=True)
    failed: list[tuple[str, str]] = []
    if args.download:
        failed = download_items(items, data_root, args.force)
    if args.only in {"all", "datasets"}:
        write_dataset_manifests(data_root, [item for item in items if item.group == "dataset"])
    if args.download and args.only in {"all", "weights"}:
        wrap_deepflr_checkpoint(data_root)
    if failed:
        for dest, message in failed:
            print(f"FAILED\t{dest}\t{message}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
