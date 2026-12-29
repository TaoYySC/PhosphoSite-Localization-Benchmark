#!/usr/bin/env python3
"""Validate PXD004573 pepXML converted-scan candidates against deposited mzXML.

PRIDE deposits 20121219_DP_ppeps_plate_mixes_c_75 as PEAK mzXML only (no matching
WIFF). pepXML run summary points at that mzXML. This script confirms each
candidate scan exists as MS2 in the local deposited mzXML and writes a
SOURCE_QUALIFIED_SUBSET validation table for Phase1 gating.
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
import gzip
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = DATA
CAND_DEFAULT = (
    ROOT
    / "tools/synthetic_dda_mapping_validation/PXD004573_bounded_original_DDA_scan_candidates.tsv"
)
OUT_DEFAULT = (
    ROOT
    / "results/synthetic_dda_preprocess/resolution/PXD004573_SOURCE_QUALIFIED_DEPOSITED_MZXML_SUBSET.tsv"
)


def iter_scans(mzxml_path: Path):
    """Stream scan attributes from (optionally gzipped) mzXML."""
    opener = gzip.open if mzxml_path.suffix == ".gz" or mzxml_path.name.endswith(".gz") else open
    # Prefer plain uncompressed path when both exist
    with opener(mzxml_path, "rb") as handle:
        # Use iterparse on binary file-like
        context = ET.iterparse(handle, events=("end",))
        for _event, elem in context:
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag != "scan":
                continue
            num = elem.attrib.get("num")
            ms_level = elem.attrib.get("msLevel")
            charge = None
            # precursorMz may carry precursorCharge
            for child in elem:
                ctag = child.tag.rsplit("}", 1)[-1]
                if ctag == "precursorMz":
                    charge = child.attrib.get("precursorCharge")
                    break
            yield {
                "scan": int(num) if num and num.isdigit() else None,
                "msLevel": int(ms_level) if ms_level and ms_level.isdigit() else None,
                "precursorCharge": int(charge) if charge and str(charge).isdigit() else None,
            }
            elem.clear()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mzxml",
        type=Path,
        required=True,
        help="Path to deposited 20121219_DP_ppeps_plate_mixes_c_75.mzXML(.gz)",
    )
    parser.add_argument("--candidates", type=Path, default=CAND_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=ROOT
        / "results/synthetic_dda_preprocess/resolution/PXD004573_deposited_mzxml_validation_stats.json",
    )
    args = parser.parse_args()

    rows = list(csv.DictReader(args.candidates.open(newline="", encoding="utf-8"), delimiter="\t"))
    want = {int(r["converted_scan"]) for r in rows if str(r.get("converted_scan") or "").isdigit()}
    print(f"candidates={len(rows)} unique_scans={len(want)} mzxml={args.mzxml}")

    found: dict[int, dict] = {}
    n_total = 0
    n_ms2 = 0
    for scan in iter_scans(args.mzxml):
        n_total += 1
        if scan["msLevel"] == 2:
            n_ms2 += 1
        s = scan["scan"]
        if s in want:
            found[s] = scan
        if len(found) == len(want) and n_total > max(want):
            # still finish counting lightly? break early once all wanted seen
            break
    # If we broke early, n_total/n_ms2 are partial; re-scan only if needed for stats.
    # Prefer complete scan for accurate stats when file is local and manageable.
    # For large files early-break is OK; record partial flag.
    partial = len(found) == len(want)

    out_rows = []
    for r in rows:
        scan = int(r["converted_scan"])
        charge = str(r.get("charge") or "")
        hit = found.get(scan)
        if not hit:
            status = "SCAN_MISSING_IN_DEPOSITED_MZXML"
        elif hit.get("msLevel") not in (2, None):
            status = "SCAN_NOT_MS2"
        elif hit.get("precursorCharge") is not None and charge.isdigit() and int(charge) != hit["precursorCharge"]:
            status = "CHARGE_MISMATCH"
        else:
            # exact chemistry preferred but not required for inclusion (retain mismatches as review)
            if str(r.get("exact_source_chemistry_match")).lower() == "true":
                status = "SOURCE_QUALIFIED_SUBSET"
            else:
                status = "CONTRACT_CHEMISTRY_REVIEW"
        out_rows.append(
            {
                "accession": "PXD004573",
                "source_scope_row": r.get("source_scope_row"),
                "peptide_sequence": r.get("peptide_sequence"),
                "true_reference_sites": r.get("true_reference_sites"),
                "predicted_sites": r.get("predicted_sites"),
                "candidate_STY_positions": r.get("candidate_STY_positions"),
                "exact_source_chemistry_match": r.get("exact_source_chemistry_match"),
                "interprophet_probability": r.get("interprophet_probability"),
                "raw_file": "20121219_DP_ppeps_plate_mixes_c_75.mzXML",
                "scan_number": scan,
                "charge": charge,
                "source_spectrum": r.get("source_spectrum"),
                "converted_source_file": r.get("converted_source_file"),
                "mzxml_msLevel": hit.get("msLevel") if hit else "",
                "mzxml_precursorCharge": hit.get("precursorCharge") if hit else "",
                "deposited_spectrum_format": "PRIDE_PEAK_mzXML",
                "native_wiff_join": "NOT_APPLICABLE_NO_MATCHING_WIFF_DEPOSITED",
                "validation_status": status,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(out_rows[0].keys()) if out_rows else []
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)

    counts = Counter(r["validation_status"] for r in out_rows)
    stats = {
        "mzxml": str(args.mzxml),
        "candidates": len(rows),
        "unique_wanted_scans": len(want),
        "wanted_scans_found": len(found),
        "missing_scans": sorted(want - set(found)),
        "status_counts": dict(counts),
        "stream_scan_events_seen": n_total,
        "stream_ms2_seen": n_ms2,
        "early_break_after_all_found": partial and len(found) == len(want),
        "out_tsv": str(args.out),
        "note": (
            "PRIDE lists 20121219 plate-mix DDA as PEAK mzXML only; pepXML raw_data=.mzXML. "
            "Local IDA Pmix A/B/C WIFF are different acquisitions and are not used for this subset."
        ),
    }
    args.stats_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0 if counts.get("SOURCE_QUALIFIED_SUBSET", 0) >= 1 else 2


if __name__ == "__main__":
    raise SystemExit(main())
