#!/usr/bin/env python3
"""Normalize MSFragger TSV (+ optional Percolator) into a freeze-ready cohort table."""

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
import re
import sys
from pathlib import Path

ROOT = DATA
MOD_INFO_RE = re.compile(r"(\d+)([A-Z])\(([0-9.]+)\)")
PROTON_MASS = 1.007276466812
# MSFragger TSV can embed long fragment ion lists that exceed the default limit.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def precursor_mz_from_row(row: dict[str, str]) -> str:
    """MSFragger TSV stores precursor_neutral_mass; convert to m/z when needed."""
    direct = (row.get("precursor_mz") or "").strip()
    if direct:
        return direct
    neutral = (row.get("precursor_neutral_mass") or "").strip()
    charge = (row.get("charge") or "").strip()
    if not neutral or not charge:
        return ""
    try:
        z = int(float(charge))
        if z <= 0:
            return ""
        mz = (float(neutral) + z * PROTON_MASS) / z
        return f"{mz:.6f}"
    except ValueError:
        return ""


def phospho_sites_from_modinfo(mod_info: str) -> list[int]:
    sites: list[int] = []
    for match in MOD_INFO_RE.finditer(mod_info or ""):
        pos, _aa, mass = match.groups()
        try:
            mass_f = float(mass)
        except ValueError:
            continue
        if abs(mass_f - 79.9663) < 0.05 or abs(mass_f - 80.0) < 0.2:
            sites.append(int(pos))
    return sites


def load_percolator_q(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    lines = text.splitlines()
    header = lines[0].split()
    out: dict[str, dict[str, str]] = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < len(header):
            continue
        row = dict(zip(header, parts))
        psm_id = row.get("PSMId") or row.get("psmid") or row.get("SpecId") or ""
        if psm_id:
            out[psm_id] = row
    return out


def normalize(accession: str, root: Path) -> Path:
    primary = root / f"results/{accession}/formal/unified_search/formal/primary"
    runs = primary / "runs"
    out_dir = root / f"results/{accession}/formal/unified_search/normalized"
    out_dir.mkdir(parents=True, exist_ok=True)
    percolator = load_percolator_q(primary / "percolator.target.psms.txt")

    fields = [
        "psm_id",
        "search_psm_id",
        "spectrum_id",
        "raw_file",
        "native_scan",
        "scan",
        "scan_number",
        "peptide_sequence",
        "modified_peptide",
        "phospho_count",
        "predicted_sites",
        "charge",
        "precursor_mz",
        "retention_time_min",
        "psm_q_value",
        "target_decoy",
        "hyperscore",
    ]
    kept = []
    tsv_files = sorted(runs.glob("*.tsv")) if runs.is_dir() else []
    if not tsv_files:
        tsv_files = sorted(primary.glob("*.tsv"))

    for tsv in tsv_files:
        with tsv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                proteins = row.get("proteins") or ""
                if proteins.lstrip(">").startswith("rev_") or proteins.startswith("rev_"):
                    continue
                sequence = (row.get("peptide") or "").strip()
                if not sequence:
                    continue
                scannum = row.get("scannum") or ""
                charge = row.get("charge") or "0"
                phospho = phospho_sites_from_modinfo(row.get("modification_info") or "")
                phospho_count = len(phospho)
                stem = tsv.name.replace(".tsv", "").replace(".primary", "")
                run_id = stem.split(".")[0]
                raw_file = f"{run_id}.raw"
                search_id = f"{run_id}.primary.{scannum}.{scannum}.{charge}_1"
                qrow = percolator.get(search_id)
                qvalue = ""
                if qrow:
                    qvalue = qrow.get("q-value") or qrow.get("q_value") or ""
                kept.append(
                    {
                        "psm_id": f"{accession}:{raw_file}:scan={scannum}:msfragger_primary",
                        "search_psm_id": search_id,
                        "spectrum_id": f"{accession}:{raw_file}:scan={scannum}",
                        "raw_file": raw_file,
                        "native_scan": scannum,
                        "scan": scannum,
                        "scan_number": scannum,
                        "peptide_sequence": sequence,
                        "modified_peptide": row.get("modification_info") or sequence,
                        "phospho_count": phospho_count,
                        "predicted_sites": ";".join(map(str, phospho)),
                        "charge": charge,
                        "precursor_mz": precursor_mz_from_row(row),
                        "retention_time_min": row.get("retention_time") or "",
                        "psm_q_value": qvalue or ("NA_no_percolator" if not percolator else ""),
                        "target_decoy": "target",
                        "hyperscore": row.get("hyperscore") or "",
                    }
                )

    all_path = out_dir / "msfragger_target_psm.tsv"
    q_path = out_dir / "msfragger_psm_qvalue_lt_0.01.tsv"
    with all_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(kept)

    q_kept = []
    for row in kept:
        qvalue = row.get("psm_q_value") or ""
        try:
            if qvalue and 0 <= float(qvalue) < 0.01:
                q_kept.append(row)
        except ValueError:
            continue
    # Missing/failed confidence estimation is not a passing FDR result. Retain
    # every target in all_path, but never promote it into the q<0.01 file.

    with q_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(q_kept)
    print(f"{accession}: normalized targets={len(kept)} q_lt_0.01={len(q_kept)} -> {q_path}")
    return q_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    normalize(args.accession.upper(), args.root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
