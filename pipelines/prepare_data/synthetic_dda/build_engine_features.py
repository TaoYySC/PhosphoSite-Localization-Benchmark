#!/usr/bin/env python3
"""Build PhosSight engine_psm.tsv (target+decoy) from synthetic MSFragger+Percolator."""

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
import re
import sys
from pathlib import Path

ROOT = DATA
MODIFICATION_RE = re.compile(
    r"(?P<position>\d+)(?P<residue>[A-Z])\((?P<mass>[-+0-9.]+)\)"
)
# MSFragger TSV can embed long fragment lists.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

ENGINE_PSM_FIELDS = [
    "engine",
    "psm_id",
    "spectrum_id",
    "raw_file",
    "scan_number",
    "charge",
    "sequence",
    "n_phospho",
    "identification_score",
    "identification_pep",
    "identification_qvalue",
    "target_decoy",
    "retention_time",
    "hyperscore",
    "nextscore",
    "expectscore",
    "massdiff",
    "num_matched_ions",
    "tot_num_ions",
]


def load_percolator(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    out: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as handle:
        # Percolator .txt is whitespace-separated
        header = handle.readline().strip().split()
        for line in handle:
            parts = line.strip().split()
            if len(parts) < len(header):
                continue
            row = dict(zip(header, parts))
            psm_id = row.get("PSMId") or ""
            if psm_id:
                out[psm_id] = row
    return out


def phospho_count(mod_info: str, sequence: str) -> int:
    n = 0
    for match in MODIFICATION_RE.finditer(mod_info or ""):
        mass = float(match.group("mass"))
        if abs(mass - 79.96633) < 0.05:
            n += 1
    return n


def load_pin_labels(path: Path) -> dict[str, str]:
    """SpecId -> target|decoy from combined.pin Label (+1/-1)."""
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        try:
            i_id = header.index("SpecId")
            i_lab = header.index("Label")
        except ValueError:
            return {}
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(i_id, i_lab):
                continue
            spec = parts[i_id]
            lab = parts[i_lab].strip()
            if lab in {"1", "+1"}:
                out[spec] = "target"
            elif lab in {"-1"}:
                out[spec] = "decoy"
    return out


def build(accession: str, root: Path) -> dict:
    primary = root / f"results/{accession}/formal/unified_search/formal/primary"
    package = root / f"results/{accession}/benchmark_inputs/msfragger_primary"
    runs_dir = primary / "runs"
    if not runs_dir.is_dir():
        raise SystemExit(f"missing runs: {runs_dir}")

    target = load_percolator(primary / "percolator.target.psms.txt")
    decoy = load_percolator(primary / "percolator.decoy.psms.txt")
    pin_labels = load_pin_labels(primary / "combined.pin")
    score_source = "percolator"
    if not target and not decoy:
        if not pin_labels:
            raise SystemExit(
                f"missing percolator outputs and combined.pin under {primary}"
            )
        score_source = "pin_fallback"
        # Empty percolator (e.g. trainFDR rescale failure): still emit target/decoy features.

    features: list[dict[str, object]] = []
    skipped = {"no_q": 0, "not_rank1": 0}
    for tsv_path in sorted(runs_dir.glob("*.primary.tsv")):
        run = tsv_path.name.replace(".primary.tsv", "")
        with tsv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                rank = str(row.get("hit_rank") or "1").strip()
                if rank not in {"1", "1.0"}:
                    skipped["not_rank1"] += 1
                    continue
                scan = row.get("scannum") or ""
                charge = row.get("charge") or "0"
                sequence = (row.get("peptide") or "").strip()
                if not scan or not sequence:
                    continue
                psm_id = f"{run}.primary.{scan}.{scan}.{charge}_1"
                qrow = target.get(psm_id) or decoy.get(psm_id)
                if qrow is not None:
                    label = "target" if psm_id in target else "decoy"
                    score = qrow.get("score", "")
                    pep = qrow.get("posterior_error_prob", "")
                    qvalue = qrow.get("q-value", "")
                elif score_source == "pin_fallback":
                    label = pin_labels.get(psm_id)
                    if label is None:
                        # MSFragger TSV is targets-only in some layouts; map proteins.
                        proteins = (row.get("proteins") or "").lstrip(">")
                        label = "decoy" if proteins.startswith("rev_") else "target"
                    score = row.get("hyperscore") or ""
                    pep = ""
                    qvalue = "NA_percolator_empty_pin_fallback"
                else:
                    skipped["no_q"] += 1
                    continue
                features.append(
                    {
                        "engine": "MSFragger",
                        "psm_id": psm_id,
                        "spectrum_id": f"{accession}:{run}.raw:scan={scan}",
                        "raw_file": f"{run}.raw",
                        "scan_number": scan,
                        "charge": charge,
                        "sequence": sequence,
                        "n_phospho": phospho_count(
                            row.get("modification_info") or "", sequence
                        ),
                        "identification_score": score,
                        "identification_pep": pep,
                        "identification_qvalue": qvalue,
                        "target_decoy": label,
                        "retention_time": row.get("retention_time") or "",
                        "hyperscore": row.get("hyperscore") or "",
                        "nextscore": row.get("nextscore") or "",
                        "expectscore": row.get("expectscore") or "",
                        "massdiff": row.get("massdiff") or "",
                        "num_matched_ions": row.get("num_matched_ions") or "",
                        "tot_num_ions": row.get("tot_num_ions") or "",
                    }
                )

    out = package / "features" / "engine_psm.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ENGINE_PSM_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(features)

    n_t = sum(1 for r in features if r["target_decoy"] == "target")
    n_d = sum(1 for r in features if r["target_decoy"] == "decoy")
    summary = {
        "dataset": accession,
        "feature_rows": len(features),
        "targets": n_t,
        "decoys": n_d,
        "score_source": score_source,
        "skipped": skipped,
        "output": str(out),
    }
    (package / "features" / "engine_features_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(build(args.accession.upper(), args.root.resolve()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
