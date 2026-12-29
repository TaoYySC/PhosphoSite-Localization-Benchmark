#!/usr/bin/env python3
"""Prepare LuciPHOr2 / DeepMS2 / DeepRescore2 / MaxQuant package-native stubs.

Writes under results/<PXD>/benchmark_inputs/msfragger_primary/native/.
Does not invent localization scores. MaxQuant is marked not-applicable for
localization-only timing unless a published MQ localization table exists.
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
import csv
import json
from pathlib import Path

ROOT = DATA


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_status(rows: list[dict[str, str]], path: Path) -> None:
    fields = [
        "method",
        "run_id",
        "raw_file",
        "status",
        "psm_count",
        "candidate_count",
        "input_path",
        "missing_requirement",
        "detail",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.is_file():
        existing = [r for r in read_tsv(path) if r.get("method") not in {
            "LuciPHOr2", "DeepMS2-phospho", "DeepRescore2", "MaxQuant"
        }]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(existing + rows)


def prepare_dataset(accession: str, root: Path, package: Path | None = None) -> dict:
    if package is None:
        primary = root / f"results/{accession}/benchmark_inputs/msfragger_primary"
        published = root / f"results/{accession}/benchmark_inputs/published_comet_lda"
        package = primary if primary.exists() else published
    common = package / "common"
    native = package / "native"
    assets = read_tsv(common / "run_assets.tsv")
    psm_all = read_tsv(common / "psm_manifest.tsv")
    status_rows: list[dict[str, str]] = []

    # LuciPHOr2: one combined input from common PSMs + per-run MGF pointers.
    luci_dir = native / "luciphor2"
    luci_dir.mkdir(parents=True, exist_ok=True)
    luci_input = luci_dir / "luciphor_input.tsv"
    with luci_input.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for row in psm_all:
            writer.writerow(
                [
                    f"{Path(row['raw_file']).stem}.mgf",
                    int(float(row["native_scan"])),
                    int(float(row["charge"])),
                    row.get("identification_score") or "1",
                    row["peptide_sequence"],
                    "",  # modifications filled at run time if needed
                ]
            )
    (luci_dir / "README.md").write_text(
        "LuciPHOr2 package-native stub. Use adapters/luciphor/"
        "prepare_common_and_luciphor.py for full spectrum-filtered MGF+config.\n",
        encoding="utf-8",
    )
    status_rows.append(
        {
            "method": "LuciPHOr2",
            "run_id": "ALL",
            "raw_file": "",
            "status": "common_data_ready",
            "psm_count": str(len(psm_all)),
            "candidate_count": "",
            "input_path": str(luci_input.resolve()),
            "missing_requirement": "filtered_mgf_and_config",
            "detail": "stub input table written; run prepare_common_and_luciphor for executable cfg",
        }
    )

    # DeepMS2 / DeepRescore2: point at common manifests + spectra.
    for method, dirname in (
        ("DeepMS2-phospho", "deepms2"),
        ("DeepRescore2", "deeprescore2"),
    ):
        out = native / dirname
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "method": method,
            "dataset": accession,
            "psm_manifest": str((common / "psm_manifest.tsv").resolve()),
            "candidate_manifest": str((common / "candidate_manifest.tsv").resolve()),
            "run_assets": str((common / "run_assets.tsv").resolve()),
            "adapter": (
                "adapters/deepms2/prepare_deepms2.py"
                if method.startswith("DeepMS2")
                else "pipelines/prepare_data/synthetic_dda/run_phossight_components_deeprescore.sh"
            ),
        }
        meta_path = out / "preparation_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        mgf_ready = sum(a.get("mgf_available") == "True" for a in assets)
        status_rows.append(
            {
                "method": method,
                "run_id": "ALL",
                "raw_file": "",
                "status": "common_data_ready" if mgf_ready else "blocked",
                "psm_count": str(len(psm_all)),
                "candidate_count": "",
                "input_path": str(meta_path.resolve()),
                "missing_requirement": "" if mgf_ready else "MGF",
                "detail": f"mgf_runs_ready={mgf_ready}/{len(assets)}; invoke method adapter before scoring",
            }
        )

    # MaxQuant column = legacy Andromeda localization adapter (docs/Andromeda_fullcohort_v1.txt).
    # Not full MaxQuant search; same frozen-PSM + MGF → Localize.dll path as PXD000138/PXD031171.
    mq = native / "maxquant"
    mq.mkdir(parents=True, exist_ok=True)
    andromeda_full = root / f"results/Andromeda/{accession}/fullcohort_v1/standardized_predictions.tsv"
    andromeda_smoke = next(
        iter(sorted((root / f"results/Andromeda/{accession}").glob("smoke*/standardized_predictions.tsv"))),
        None,
    ) if (root / f"results/Andromeda/{accession}").is_dir() else None
    if andromeda_full.is_file() and andromeda_full.stat().st_size > 0:
        mq_status = "ready"
        mq_path_str = str(andromeda_full.resolve())
        mq_missing = ""
        mq_detail = (
            "reuse Andromeda fullcohort_v1; run via adapters/andromeda/run_benchmark.sh "
            "(adapters.andromeda.benchmark + Localize.dll)"
        )
    elif andromeda_smoke and andromeda_smoke.is_file():
        mq_status = "partial_ready"
        mq_path_str = str(andromeda_smoke.resolve())
        mq_missing = "fullcohort_andromeda_run"
        mq_detail = "smoke Andromeda exists; expand with run_benchmark.sh → fullcohort_v1"
    else:
        mq_status = "common_data_ready"
        mq_path_str = str((package / "common/psm_manifest.tsv").resolve())
        mq_missing = "andromeda_fullcohort_run"
        mq_detail = (
            "inputs ready for Andromeda adapter; "
            f"bash adapters/andromeda/run_benchmark.sh {accession}"
        )
    mq_meta = {
        "method": "MaxQuant",
        "alias": "Andromeda",
        "dataset": accession,
        "status": mq_status,
        "adapter": "adapters.andromeda.benchmark",
        "runner": "adapters/andromeda/run_benchmark.sh",
        "doc": "docs/Andromeda_fullcohort_v1.txt",
        "predictions": mq_path_str,
        "note": mq_detail,
    }
    mq_path = mq / "preparation_metadata.json"
    mq_path.write_text(json.dumps(mq_meta, indent=2) + "\n", encoding="utf-8")
    status_rows.append(
        {
            "method": "MaxQuant",
            "run_id": "ALL",
            "raw_file": "",
            "status": mq_status,
            "psm_count": str(len(psm_all)),
            "candidate_count": "",
            "input_path": mq_path_str,
            "missing_requirement": mq_missing,
            "detail": mq_detail,
        }
    )

    write_status(status_rows, native / "tool_input_status.tsv")
    summary = {
        "dataset": accession,
        "extended_methods": ["LuciPHOr2", "DeepMS2-phospho", "DeepRescore2", "MaxQuant"],
        "records": len(status_rows),
    }
    (native / "extended_methods_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--package", type=Path, default=None)
    args = parser.parse_args()
    summary = prepare_dataset(
        args.accession.upper(),
        args.root.resolve(),
        package=args.package.resolve() if args.package else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
