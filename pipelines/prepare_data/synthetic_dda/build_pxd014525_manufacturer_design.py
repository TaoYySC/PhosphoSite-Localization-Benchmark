#!/usr/bin/env python3
"""Lock PXD014525 manufacturer synthetic design (JPT SpikeMix 52/54 + Sigma MSP).

Resolves the LQGSGVSLASK conflict by preferring the manufacturer datasheet
(S4/S7/S10 triphosphate; mass 1285.4758) over the later inconsistent two-site
entry that still quotes the triphosphate mass.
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
import re
from pathlib import Path

from openpyxl import load_workbook

ROOT = DATA
ORIG = ROOT / "data/PXD014525/ground_truth/literature_round2/originals"
OUT_DIR = ROOT / "results/synthetic_dda_preprocess/resolution"


def sty_positions(seq: str) -> list[int]:
    return [i + 1 for i, aa in enumerate(seq) if aa in "STY"]


def parse_spt_kit54(path: Path) -> list[dict]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb["Annotation Ser-Thr-Phospho PTMs"]
    rows = list(ws.iter_rows(values_only=True))
    # Header row with Running Number
    hdr_i = next(i for i, r in enumerate(rows) if r and r[0] == "Running Number")
    out = []
    for r in rows[hdr_i + 1 :]:
        if not r or r[0] is None:
            continue
        if not isinstance(r[0], (int, float)) and not str(r[0]).isdigit():
            break
        wt = str(r[1] or "").strip()
        coded = str(r[2] or "").strip()
        if not wt or not coded:
            continue
        # X = Phosphoser, Z = Phosphothr in coded sequence
        sites = [i + 1 for i, aa in enumerate(coded) if aa in {"X", "Z"}]
        out.append(
            {
                "source_catalog": "JPT_SpikeMix_PTM_Kit54_SPT-PTM-POOL-Stphospho",
                "source_file": str(path),
                "catalog_row": int(r[0]),
                "peptide_sequence": wt,
                "catalog_coded_sequence": coded,
                "phospho_sites": ";".join(map(str, sites)),
                "phosphate_count": len(sites),
                "candidate_STY_positions": ";".join(map(str, sty_positions(wt))),
                "monoisotopic_mw_phospho": r[6],
                "evidence_classification": "MANUFACTURER_CATALOG",
            }
        )
    wb.close()
    return out


def parse_spt_kit52_tyr(path: Path) -> list[dict]:
    wb = load_workbook(path, read_only=True, data_only=True)
    if "Annotation Tyr PTMs" not in wb.sheetnames:
        wb.close()
        return []
    ws = wb["Annotation Tyr PTMs"]
    rows = list(ws.iter_rows(values_only=True))
    # Kit 52 is phosphotyrosine; find a phospho product column pair similar to kit54
    # Sheet layout: Running Number, Sequence (wt), coded, then unmodified MW, phospho MW blocks
    hdr_i = next((i for i, r in enumerate(rows) if r and r[0] == "Running Number"), None)
    if hdr_i is None:
        wb.close()
        return []
    out = []
    for r in rows[hdr_i + 1 :]:
        if not r or r[0] is None:
            continue
        if not isinstance(r[0], (int, float)) and not str(r[0]).isdigit():
            break
        wt = str(r[1] or "").strip()
        coded = str(r[2] or "").strip()
        if not wt or not coded:
            continue
        # For Tyr sheet, phosphorylated Tyr often coded as special residue; fall back to Y positions
        # if coded marks phospho-Y as a non-Y letter.
        sites = [i + 1 for i, (a, b) in enumerate(zip(wt, coded)) if a == "Y" and b != "Y"]
        if not sites and "Y" in wt:
            # Some catalogs list only phospho forms already in wt notation — leave unresolved
            continue
        if not sites:
            continue
        out.append(
            {
                "source_catalog": "JPT_SpikeMix_PTM_Kit52_SPT-PTM-POOL-Yphospho",
                "source_file": str(path),
                "catalog_row": int(r[0]),
                "peptide_sequence": wt,
                "catalog_coded_sequence": coded,
                "phospho_sites": ";".join(map(str, sites)),
                "phosphate_count": len(sites),
                "candidate_STY_positions": ";".join(map(str, sty_positions(wt))),
                "monoisotopic_mw_phospho": r[6] if len(r) > 6 else "",
                "evidence_classification": "MANUFACTURER_CATALOG",
            }
        )
    wb.close()
    return out


def lock_sigma_conflict(conflict_json: Path) -> dict:
    payload = json.loads(conflict_json.read_text(encoding="utf-8"))
    return {
        "source_catalog": "Sigma_MSP1L_Table2",
        "source_file": payload.get("manufacturer_original"),
        "catalog_row": "Table2",
        "peptide_sequence": "LQGSGVSLASK",
        "catalog_coded_sequence": payload.get("manufacturer_notation"),
        "phospho_sites": ";".join(map(str, payload.get("manufacturer_sites_1based") or [])),
        "phosphate_count": int(payload.get("manufacturer_phosphates") or 0),
        "candidate_STY_positions": ";".join(map(str, sty_positions("LQGSGVSLASK"))),
        "monoisotopic_mw_phospho": payload.get("manufacturer_light_monoisotopic_mass"),
        "evidence_classification": "MANUFACTURER_DATASHEET_LOCKED",
        "conflict_resolution": (
            "Prefer manufacturer S4/S7/S10 triphosphate; reject later S4/S7 multiplicity-2 "
            "entry that still quotes triphosphate mass 1285.48"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spt-xlsx",
        type=Path,
        default=ORIG / "SPT-Set-Non-quantified-PTM-Peptide-List-V04.xlsx",
    )
    parser.add_argument(
        "--conflict-json",
        type=Path,
        default=ROOT / "tools/synthetic_dda_mapping_validation/PXD014525_manufacturer_site_conflict.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR / "PXD014525_manufacturer_locked_design.tsv",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=OUT_DIR / "PXD014525_manufacturer_locked_design_stats.json",
    )
    args = parser.parse_args()

    rows = []
    rows.extend(parse_spt_kit54(args.spt_xlsx))
    rows.extend(parse_spt_kit52_tyr(args.spt_xlsx))
    rows.append(lock_sigma_conflict(args.conflict_json))

    # Keep forms with localization ambiguity (STY > phosphate count) or multi-STY
    for r in rows:
        sty = [x for x in (r.get("candidate_STY_positions") or "").split(";") if x]
        r["localization_ambiguous"] = len(sty) > int(r.get("phosphate_count") or 0)
        r["accession"] = "PXD014525"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "accession",
        "source_catalog",
        "source_file",
        "catalog_row",
        "peptide_sequence",
        "catalog_coded_sequence",
        "phospho_sites",
        "phosphate_count",
        "candidate_STY_positions",
        "localization_ambiguous",
        "monoisotopic_mw_phospho",
        "evidence_classification",
        "conflict_resolution",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    stats = {
        "n_design_forms": len(rows),
        "by_catalog": {},
        "ambiguous_forms": sum(1 for r in rows if r.get("localization_ambiguous")),
        "single_phospho": sum(1 for r in rows if int(r.get("phosphate_count") or 0) == 1),
        "out_tsv": str(args.out),
        "note": (
            "Design-only lock. PhosTest DDA MaxQuant results were NOT deposited "
            "(txt-DDA-analyses.zip summary has 0 PhosTest runs; MOESM11 MaxQuant column empty). "
            "Scan/charge join requires ThermoRawFileParser + MSFragger on the 12 local PhosTest RAWs."
        ),
    }
    for r in rows:
        cat = r["source_catalog"]
        stats["by_catalog"][cat] = stats["by_catalog"].get(cat, 0) + 1
    args.stats_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
