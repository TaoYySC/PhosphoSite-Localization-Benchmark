#!/usr/bin/env python3
"""Run the official DeepMS2-phospho inference stages without training."""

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

import os
import argparse
import concurrent.futures
import subprocess
import time
from pathlib import Path


ROOT = DATA
R_SCRIPT = Path(os.environ.get("RSCRIPT", "Rscript"))
R_DRIVER = CODE / "adapters/deepms2/run_deepms2_official.R"
DEEPMS2 = ROOT / "tools/DeepMS2-phospho"
PREDICT = ROOT / "tools/DeepDIA/src/predict_ms2.py"
MODELS = {
    2: ROOT / "tools/DeepDIA/data/models/charge2/epoch_035.hdf5",
    3: ROOT / "tools/DeepDIA/data/models/charge3/epoch_034.hdf5",
}


def run(command: list[str], log, cwd: Path = ROOT) -> None:
    started = time.time()
    log.write(f"COMMAND: {' '.join(command)}\n")
    log.flush()
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        log.write(line)
    return_code = process.wait()
    log.write(f"RETURN_CODE: {return_code}\nELAPSED_SECONDS: {time.time() - started:.3f}\n")
    log.flush()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def run_parallel_msp(work: Path, log) -> None:
    json_files = sorted((work / "msp").glob("*_charge*.prediction.ions.json"))
    if len(json_files) != 6:
        raise ValueError(f"Expected six ion JSON files, found {len(json_files)}")

    jobs: list[tuple[list[str], Path]] = []
    for json_file in json_files:
        # Empty {} stubs from residue classes with no peptides must not enter
        # the official ions_to_msp writer (it crashes on empty spectra).
        payload = json_file.read_text(encoding="utf-8").strip()
        if payload in {"", "{}", "[]"}:
            empty_msp = work / "msp" / f"{json_file.name.replace('.prediction.ions.json', '')}.msp"
            empty_msp.write_text("", encoding="utf-8")
            log.write(f"SKIP_EMPTY_IONS: {json_file.name}\n")
            continue
        shard_root = work / "msp_shards" / json_file.stem
        shard_msp = shard_root / "msp"
        shard_msp.mkdir(parents=True, exist_ok=True)
        shard_json = shard_msp / json_file.name
        if not shard_json.exists():
            shard_json.symlink_to(json_file)
        command = [str(R_SCRIPT), str(R_DRIVER), str(DEEPMS2), str(shard_root), "ions_to_msp"]
        jobs.append((command, shard_msp))
    if not jobs:
        raise ValueError(f"No non-empty ion JSON files under {work / 'msp'}")

    def execute(job: tuple[list[str], Path]):
        command, shard_msp = job
        started = time.time()
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        return command, shard_msp, result, time.time() - started

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        completed = list(executor.map(execute, jobs))
    for command, shard_msp, result, elapsed in completed:
        log.write(f"COMMAND: {' '.join(command)}\n{result.stdout}")
        log.write(f"RETURN_CODE: {result.returncode}\nELAPSED_SECONDS: {elapsed:.3f}\n")
        print(result.stdout, end="")
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, command)
        products = list(shard_msp.glob("*.msp"))
        if len(products) != 1:
            raise ValueError(f"Expected one MSP product in {shard_msp}, found {len(products)}")
        products[0].replace(work / "msp" / products[0].name)
    log.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[
            "PXD000138",
            "PXD031171",
            "PXD023665",
            "PXD028601",
            "PXD006722",
            "PXD007058",
            "PXD004573",
            "PXD008707",
            "PXD013210",
            "PXD014525",
            "PXD000759",
        ],
        required=True,
    )
    parser.add_argument(
        "--variant", choices=["pilot", "full", "supplement", "fullcohort"], default="full"
    )
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "results/three_methods_reproduction"
    )
    args = parser.parse_args()

    work = args.output_root / f"DeepMS2-phospho/{args.dataset}/{args.variant}"
    log_dir = args.log_dir or ROOT / "logs/three_methods_reproduction"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"deepms2_{args.dataset}_{args.variant}.log"
    with log_path.open("w", encoding="utf-8") as log:
        if not args.skip_generate:
            run(
                [str(R_SCRIPT), str(R_DRIVER), str(DEEPMS2), str(work), "generate"],
                log,
            )

        peptide_files = sorted(work.glob("*phospho1.peptide.csv"))
        if len(peptide_files) != 3:
            raise ValueError(f"Expected three candidate files, found {len(peptide_files)}")

        def peptide_rows(path: Path) -> int:
            with path.open() as handle:
                return max(0, sum(1 for _ in handle) - 1)

        (work / "msp").mkdir(parents=True, exist_ok=True)
        nonempty = [path for path in peptide_files if peptide_rows(path) > 0]
        empty = [path for path in peptide_files if peptide_rows(path) == 0]
        # Cohorts without Y (e.g. PXD004573) still emit an empty Yphospho1 file;
        # write empty ion JSON stubs so later stages keep a 6-file layout.
        for path in empty:
            for charge in (2, 3):
                out = work / "msp" / f"{path.stem}_charge{charge}.prediction.ions.json"
                out.write_text("{}\n", encoding="utf-8")
        if not nonempty:
            raise ValueError(f"No non-empty phosphopeptide candidate files under {work}")
        for charge in (2, 3):
            outputs = [
                work / "msp" / f"{path.stem}_charge{charge}.prediction.ions.json"
                for path in nonempty
            ]
            command = [
                "conda", "run", "-n", "phossight-tf", "python", str(PREDICT),
                "--in", *[str(path) for path in nonempty],
                "--model", str(MODELS[charge]),
                "--charge", str(charge),
                "--out", *[str(path) for path in outputs],
            ]
            run(command, log)

        run_parallel_msp(work, log)
        # Drop empty MSP stubs so official spectral_matching does not parse them.
        for msp in (work / "msp").glob("*.msp"):
            if msp.stat().st_size == 0:
                log.write(f"REMOVE_EMPTY_MSP: {msp.name}\n")
                msp.unlink()
        for stage in ("spectral_matching", "write_result"):
            run([str(R_SCRIPT), str(R_DRIVER), str(DEEPMS2), str(work), stage], log)

    print(f"log={log_path}")


if __name__ == "__main__":
    main()
