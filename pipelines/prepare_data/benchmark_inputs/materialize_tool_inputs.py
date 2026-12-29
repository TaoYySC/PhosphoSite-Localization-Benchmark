#!/usr/bin/env python3
"""Materialize native-ready inputs from the truth-blind common manifests."""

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
from collections import Counter
from argparse import Namespace
from pathlib import Path

from adapters.ascorepro.prepare_input import prepare as prepare_ascorepro
from adapters.phosphors.prepare_input import prepare as prepare_phosphors
from adapters.ptmprophet.prepare_input import prepare as prepare_ptmprophet


ROOT = DATA
DEFAULT_PACKAGE = ROOT / "results/PXD000138/benchmark_inputs/andromeda_exploratory"

STATUS_FIELDS = [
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


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def line_count(path: Path) -> int:
    with path.open() as handle:
        return max(0, sum(1 for _ in handle) - 1)


def candidate_ion_status(
    native: Path, run_id: str, expected_candidates: int
) -> tuple[bool, Path, str]:
    output = native / "candidate_ions" / run_id
    tensor_path = output / "candidate_ions.npz"
    summary_path = output / "summary.json"
    if not tensor_path.is_file() or not summary_path.is_file():
        return False, tensor_path, "candidate ion tensors have not been built"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        return False, tensor_path, f"invalid candidate ion summary: {error}"
    complete = (
        summary.get("candidates") == expected_candidates
        and summary.get("success") == expected_candidates
        and summary.get("failed") == 0
    )
    if not complete:
        return (
            False,
            tensor_path,
            "candidate ion tensors are incomplete "
            f"(expected={expected_candidates}, success={summary.get('success')}, "
            f"failed={summary.get('failed')})",
        )
    return True, tensor_path, "truth-blind candidate ion tensors complete"


def phossight_feature_counts(package: Path) -> tuple[Path, Counter]:
    path = package / "features/engine_psm.tsv"
    counts = Counter()
    if not path.is_file():
        return path, counts
    for row in read_tsv(path):
        raw_file = row.get("raw_file", "")
        run_id = Path(raw_file).stem
        label = row.get("target_decoy", "").lower()
        if run_id and label in {"target", "decoy"}:
            counts[(run_id, label)] += 1
    return path, counts


def materialize(args: argparse.Namespace) -> dict:
    package = args.package.resolve()
    common = package / "common"
    native = package / "native"
    native.mkdir(parents=True, exist_ok=True)
    assets = read_tsv(common / "run_assets.tsv")
    status_rows = []
    methods = set(args.methods.split(","))
    phossight_path, phossight_counts = phossight_feature_counts(package)

    for asset in assets:
        run_id = asset["run_id"]
        raw_file = asset["raw_file"]
        run_common = common / "runs" / run_id
        manifest = run_common / "psm_manifest.tsv"
        psm_count = line_count(manifest)
        candidate_count = line_count(run_common / "candidate_manifest.tsv")

        if "phosphors" in methods:
            output = native / "phosphors" / run_id
            if asset["mgf_available"].lower() != "true":
                status_rows.append(
                    {
                        "method": "phosphoRS",
                        "run_id": run_id,
                        "raw_file": raw_file,
                        "status": "blocked",
                        "psm_count": psm_count,
                        "candidate_count": candidate_count,
                        "input_path": "",
                        "missing_requirement": "MGF",
                        "detail": asset["mgf_path"],
                    }
                )
            else:
                prepare_phosphors(
                    Namespace(
                        manifest=manifest,
                        mgf=Path(asset["mgf_path"]),
                        output_dir=output,
                        mass_tolerance=args.fragment_tolerance,
                        max_isoforms=args.max_isoforms,
                        max_ptm=args.max_ptm,
                        neutral_loss=args.phosphors_neutral_loss,
                        fixed_carbamidomethyl_c=False,
                    )
                )
                status_rows.append(
                    {
                        "method": "phosphoRS",
                        "run_id": run_id,
                        "raw_file": raw_file,
                        "status": "ready",
                        "psm_count": psm_count,
                        "candidate_count": candidate_count,
                        "input_path": str((output / "input.xml").resolve()),
                        "missing_requirement": "",
                        "detail": "truth-blind XML with selected experimental peaks",
                    }
                )

        if "ascorepro" in methods:
            output = native / "ascorepro" / run_id
            mzml = Path(asset["mzml_path"])
            ready = asset["mzml_available"].lower() == "true" and mzml.is_file()
            if ready:
                prepare_ascorepro(
                    Namespace(
                        manifest=manifest,
                        output_dir=output,
                        scans_path=str(mzml.resolve()),
                        tool_output_path=str((output / "top_summary.tsv").resolve()),
                        tool_peptides_path=str((output / "peptides.tsv").resolve()),
                        tool_candidate_output_path=str(
                            (output / "candidate_scores.tsv").resolve()
                        ),
                        tool_error_output_path=str((output / "errors.tsv").resolve()),
                        max_peptides=args.max_isoforms,
                    )
                )
                status_rows.append(
                    {
                        "method": "AScorePro",
                        "run_id": run_id,
                        "raw_file": raw_file,
                        "status": "ready",
                        "psm_count": psm_count,
                        "candidate_count": candidate_count,
                        "input_path": str((output / "options.json").resolve()),
                        "missing_requirement": "",
                        "detail": "peptides/options prepared; spectrum path frozen",
                    }
                )
            else:
                status_rows.append(
                    {
                        "method": "AScorePro",
                        "run_id": run_id,
                        "raw_file": raw_file,
                        "status": "blocked",
                        "psm_count": psm_count,
                        "candidate_count": candidate_count,
                        "input_path": "",
                        "missing_requirement": "mzML",
                        "detail": str(mzml),
                    }
                )

        if "ptmprophet" in methods:
            output = native / "ptmprophet" / run_id
            indexed = Path(asset["indexed_mzml_path"])
            if asset["indexed_mzml_available"].lower() != "true":
                status_rows.append(
                    {
                        "method": "PTMProphet",
                        "run_id": run_id,
                        "raw_file": raw_file,
                        "status": "blocked",
                        "psm_count": psm_count,
                        "candidate_count": candidate_count,
                        "input_path": "",
                        "missing_requirement": "indexed_mzML",
                        "detail": str(indexed.resolve()),
                    }
                )
            else:
                output.mkdir(parents=True, exist_ok=True)
                pepxml = output / f"{run_id}.benchmark.pepXML"
                prepare_ptmprophet(
                    Namespace(
                        manifest=manifest,
                        mzml=indexed,
                        output=pepxml,
                        analysis_date="1970-01-01T00:00:00Z",
                    )
                )
                status_rows.append(
                    {
                        "method": "PTMProphet",
                        "run_id": run_id,
                        "raw_file": raw_file,
                        "status": "ready",
                        "psm_count": psm_count,
                        "candidate_count": candidate_count,
                        "input_path": str(pepxml.resolve()),
                        "missing_requirement": "",
                        "detail": "canonical truth-blind pepXML",
                    }
                )

        candidate_ready, candidate_path, candidate_detail = candidate_ion_status(
            native, run_id, candidate_count
        )
        for method, requirement in (
            ("DeepFLR", "candidate-specific observed 36-channel tensors"),
            ("Prosit-PTM", "candidate-specific observed 174-channel tensors"),
        ):
            if method.lower().replace("-", "") not in methods:
                continue
            status_rows.append(
                {
                    "method": method,
                    "run_id": run_id,
                    "raw_file": raw_file,
                    "status": "ready" if candidate_ready else "common_data_ready",
                    "psm_count": psm_count,
                    "candidate_count": candidate_count,
                    "input_path": str(
                        candidate_path.resolve() if candidate_ready else run_common.resolve()
                    ),
                    "missing_requirement": "" if candidate_ready else requirement,
                    "detail": candidate_detail,
                }
            )

        if "phossight" in methods:
            target_count = phossight_counts[(run_id, "target")]
            decoy_count = phossight_counts[(run_id, "decoy")]
            feature_ready = target_count > 0 and decoy_count > 0
            status_rows.append(
                {
                    "method": "PhosSight",
                    "run_id": run_id,
                    "raw_file": raw_file,
                    "status": "ready" if feature_ready else "common_data_ready",
                    "psm_count": psm_count,
                    "candidate_count": candidate_count,
                    "input_path": str(
                        phossight_path.resolve() if feature_ready else run_common.resolve()
                    ),
                    "missing_requirement": (
                        "" if feature_ready else "engine feature matrix and genuine target/decoy rows"
                    ),
                    "detail": (
                        f"genuine engine features: targets={target_count}, decoys={decoy_count}"
                        if feature_ready
                        else "RAW, MGF, RT and candidate tables are prepared"
                    ),
                }
            )

    status_path = native / "tool_input_status.tsv"
    # Preserve extended-method rows written by prepare_extended_methods.py
    extended_methods = {"LuciPHOr2", "DeepMS2-phospho", "DeepRescore2", "MaxQuant"}
    preserved: list[dict[str, str]] = []
    if status_path.is_file():
        with status_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row.get("method") in extended_methods:
                    preserved.append({field: row.get(field, "") for field in STATUS_FIELDS})
    with status_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(status_rows + preserved)
    summary = {
        "status": "passed",
        "package": str(package),
        "methods_requested": sorted(methods),
        "records": len(status_rows),
        "status_counts": {},
    }
    for row in status_rows:
        key = f"{row['method']}:{row['status']}"
        summary["status_counts"][key] = summary["status_counts"].get(key, 0) + 1
    (native / "materialization_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument(
        "--methods",
        default="phosphors,ascorepro,ptmprophet,deepflr,phossight",
    )
    parser.add_argument("--fragment-tolerance", type=float, default=0.02)
    parser.add_argument("--max-isoforms", type=int, default=200)
    parser.add_argument("--max-ptm", type=int, default=20)
    parser.add_argument(
        "--phosphors-neutral-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    summary = materialize(parser.parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

