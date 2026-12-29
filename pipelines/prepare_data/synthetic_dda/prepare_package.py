#!/usr/bin/env python3
"""Phase 5: build Andromeda-compatible common package (no prositptm)."""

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
from collections import defaultdict
from pathlib import Path

from pipelines.prepare_data.synthetic_dda.config import load_dataset, resolve_path

ROOT = DATA


def _raw_lookup(accession: str, root: Path) -> dict[str, Path]:
    """Map run_id -> absolute RAW path from dataset YAML when available."""
    try:
        cfg = load_dataset(accession, root=root)
    except Exception:
        return {}
    out: dict[str, Path] = {}
    for run in cfg.get("runs") or []:
        run_id = run.get("run_id")
        raw_path = run.get("raw_path")
        if not run_id or not raw_path:
            continue
        out[str(run_id)] = resolve_path(cfg, raw_path)
    return out


def sty_sites(sequence: str) -> list[int]:
    return [i + 1 for i, aa in enumerate(sequence) if aa in "STY"]


def proforma(sequence: str, site: int) -> str:
    return sequence[: site - 1] + f"{sequence[site - 1]}[UNIMOD:21]" + sequence[site:]


def build_package(accession: str, root: Path) -> dict:
    frozen_path = root / f"results/{accession}/dl_benchmark_v1/benchmark_psm.tsv"
    if not frozen_path.is_file():
        raise FileNotFoundError(frozen_path)
    rows = list(csv.DictReader(frozen_path.open(newline="", encoding="utf-8"), delimiter="\t"))
    package = root / f"results/{accession}/benchmark_inputs/msfragger_primary"
    common = package / "common"
    runs_dir = common / "runs"
    common.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    psm_fields = [
        "benchmark_psm_id",
        "spectrum_id",
        "dataset",
        "raw_file",
        "native_scan",
        "peptide_sequence",
        "charge",
        "precursor_mz",
        "n_phospho",
        "candidate_sites",
        "candidate_site_count",
        "candidate_combination_count",
        "other_modifications",
        "fragmentation",
        "retention_time_min",
        "identification_engine",
        "identification_score",
        "identification_pep",
        "identification_qvalue",
        "identification_branch",
        "identification_cohort",
        "source_psm_id",
    ]
    cand_fields = [
        "candidate_id",
        "benchmark_psm_id",
        "spectrum_id",
        "candidate_rank",
        "candidate_sites",
        "modified_sequence_proforma",
        "peptide_sequence",
        "charge",
        "n_phospho",
        "other_modifications",
    ]

    common_rows = []
    cand_rows = []
    by_run: dict[str, list[dict]] = defaultdict(list)
    raw_by_run = _raw_lookup(accession, root)

    for row in rows:
        sequence = row["peptide_sequence"]
        sites = sty_sites(sequence)
        site_text = ";".join(map(str, sites))
        # single-phospho isoforms = one candidate per STY site
        combo_count = len(sites)
        # Always prefer unique frozen psm_id. search_psm_id can collide across
        # runs (e.g. PXD007058), which then mis-assigns per-run candidates.
        search_id = row.get("psm_id") or row.get("search_psm_id")
        if not search_id:
            raise ValueError(f"missing psm_id/search_psm_id for row in {accession}")
        spectrum_id = row.get("spectrum_id") or f"{accession}:{row['raw_file']}:scan={row['native_scan']}"
        ox = row.get("oxidation_sites") or ""
        mods = []
        for part in ox.split(";"):
            part = part.strip()
            if not part:
                continue
            mods.append({"name": "Oxidation", "position": int(part)})
        other = json.dumps(mods, separators=(",", ":"))
        common_row = {
            "benchmark_psm_id": search_id,
            "spectrum_id": spectrum_id,
            "dataset": accession,
            "raw_file": row["raw_file"],
            "native_scan": str(row["native_scan"]),
            "peptide_sequence": sequence,
            "charge": str(row["charge"]),
            "precursor_mz": row.get("precursor_mz") or "",
            "n_phospho": "1",
            "candidate_sites": site_text,
            "candidate_site_count": str(len(sites)),
            "candidate_combination_count": str(combo_count),
            "other_modifications": other,
            "fragmentation": "HCD",
            "retention_time_min": row.get("retention_time_min") or "",
            "identification_engine": "MSFragger",
            "identification_score": "",
            "identification_pep": "",
            "identification_qvalue": "",
            "identification_branch": "msfragger_primary_or_phase1_subset",
            "identification_cohort": "synthetic_dda_preprocess",
            "source_psm_id": row["psm_id"],
        }
        common_rows.append(common_row)
        by_run[row["run_id"]].append(common_row)
        for rank, site in enumerate(sites, start=1):
            cand_rows.append(
                {
                    "candidate_id": f"{search_id}|sites={site}",
                    "benchmark_psm_id": search_id,
                    "spectrum_id": spectrum_id,
                    "candidate_rank": str(rank),
                    "candidate_sites": str(site),
                    "modified_sequence_proforma": proforma(sequence, site),
                    "peptide_sequence": sequence,
                    "charge": str(row["charge"]),
                    "n_phospho": "1",
                    "other_modifications": other,
                }
            )

        # Align frozen runtime fields expected by Andromeda
        row["spectrum_id"] = spectrum_id
        row["search_psm_id"] = search_id
        row["candidate_sites"] = site_text
        row["candidate_count"] = str(len(sites))

    # Rewrite frozen with aligned identity fields (still truth-blind)
    frozen_fields = list(rows[0].keys())
    with frozen_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=frozen_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    with (common / "psm_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=psm_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(common_rows)
    with (common / "candidate_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cand_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(cand_rows)

    assets = []
    cand_by_run: dict[str, list[dict]] = defaultdict(list)
    psm_id_to_run = {
        psm["benchmark_psm_id"]: run_id for run_id, psms in by_run.items() for psm in psms
    }
    for cand in cand_rows:
        run_id = psm_id_to_run.get(cand["benchmark_psm_id"])
        if run_id:
            cand_by_run[run_id].append(cand)

    for run_id, psms in sorted(by_run.items()):
        raw_file = psms[0]["raw_file"]
        spectra = root / f"results/{accession}/formal/spectra/{run_id}"
        run_common = runs_dir / run_id
        run_common.mkdir(parents=True, exist_ok=True)
        with (run_common / "psm_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=psm_fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(psms)
        with (run_common / "candidate_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=cand_fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(cand_by_run.get(run_id, []))
        mgf_path = spectra / f"{run_id}.mgf"
        mzml_path = spectra / f"{run_id}.mzML"
        indexed_path = spectra / f"{run_id}.indexed.mzML"
        metadata_path = spectra / f"{run_id}-metadata.txt"
        raw_path = raw_by_run.get(run_id)
        assets.append(
            {
                "raw_file": raw_file,
                "run_id": run_id,
                "raw_path": str(raw_path) if raw_path else "",
                "raw_available": str(bool(raw_path and raw_path.is_file())),
                "mgf_path": str(mgf_path),
                "mgf_available": str(mgf_path.is_file()),
                "mzml_path": str(mzml_path),
                "mzml_available": str(mzml_path.is_file()),
                "indexed_mzml_path": str(indexed_path),
                "indexed_mzml_available": str(indexed_path.is_file()),
                "metadata_path": str(metadata_path),
                "metadata_available": str(metadata_path.is_file()),
                "fragmentation_method": "HCD",
                "acquisition_method": "",
                "normalized_collision_energy": "",
                "collision_energy_source": "",
                "psm_count": str(len(psms)),
            }
        )
    asset_fields = [
        "raw_file",
        "run_id",
        "raw_path",
        "raw_available",
        "mgf_path",
        "mgf_available",
        "mzml_path",
        "mzml_available",
        "indexed_mzml_path",
        "indexed_mzml_available",
        "metadata_path",
        "metadata_available",
        "fragmentation_method",
        "acquisition_method",
        "normalized_collision_energy",
        "collision_energy_source",
        "psm_count",
    ]
    with (common / "run_assets.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=asset_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(assets)

    summary = {
        "dataset": accession,
        "package": str(package),
        "psm_count": len(common_rows),
        "candidate_count": len(cand_rows),
        "run_count": len(assets),
        "prositptm_included": False,
        "methods_default": [
            "phosphors",
            "ascorepro",
            "ptmprophet",
            "deepflr",
            "phossight",
            "luciphor2",
            "deepms2",
            "deeprescore2",
            "maxquant",
        ],
    }
    (package / "package_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    summary = build_package(args.accession.upper(), args.root.resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
