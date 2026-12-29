#!/usr/bin/env python3
"""Prepare PXD031171 for the native Prosit-22PTM localization pipeline from the
published, unfiltered Comet mzIdentML files.

The paper pipeline needs search results at about 100% FDR, because Percolator
separates targets from decoys. The benchmark table of PXD031171 only keeps the
PSMs that passed the published threshold (385 decoys), so the unfiltered rank-1
hit of every spectrum is taken from the original mzIdentML instead. For every
benchmark-cohort scan the peptide, modifications and charge are identical to the
published identification (checked at preparation time). No re-search is done and
no truth information is read.

Output is minimal MSFragger-style pepXML read by the paper Oktoberfest snapshot.
Decoy proteins are prefixed with "rev_" so that the reader recognises them.
Score mapping: hyperscore := Comet xcorr, matched ions := matched peaks,
total ions := 2 * (length - 1), nextscore := 0, expect := 1.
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
import collections
from pathlib import Path
from xml.sax.saxutils import quoteattr

from pyteomics import mzid

from adapters.prosit_ptm.prepare_run import link, write_config

PROTON = 1.00727646688
MOD_NAME = {"Oxidation": "(ox)", "Phospho": "(ph)", "Deamidated": "(de)"}


def canonical(sequence: str, mods: list[tuple[int, str]]) -> str:
    at = collections.defaultdict(list)
    for location, name in mods:
        at[location].append(name)
    out = ""
    for index, residue in enumerate(sequence, start=1):
        out += residue + "".join(MOD_NAME.get(name, "(?)") for name in at.get(index, []))
    return out


def spectrum_rows(path: Path):
    for spectrum in mzid.read(str(path), retrieve_refs=True):
        items = spectrum["SpectrumIdentificationItem"]
        if len(items) != 1:
            raise ValueError(f"{path.name}: expected one rank-1 hit per spectrum")
        item = items[0]
        evidence = item.get("PeptideEvidenceRef")
        evidence = evidence if isinstance(evidence, list) else [evidence]
        mods = [
            (mod["location"], mod.get("name"), float(mod["monoisotopicMassDelta"]))
            for mod in item.get("Modification", [])
        ]
        yield {
            "scan": int(spectrum["scan number(s)"]),
            "sequence": item["PeptideSequence"],
            "mods": mods,
            "charge": int(item["chargeState"]),
            "exp_mz": float(item["experimentalMassToCharge"]),
            "calc_mz": float(item["calculatedMassToCharge"]),
            "decoy": all(bool(pe.get("isDecoy")) for pe in evidence),
            "protein": evidence[0]["accession"].lstrip("#"),
            "matched": int(item.get("number of matched peaks", 0)),
            "xcorr": float(item.get("SEQUEST:xcorr", 0.0)),
        }


def write_pepxml(rows: list[dict], run: str, path: Path) -> None:
    with path.open("w", encoding="utf-8") as out:
        out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        out.write('<msms_pipeline_analysis xmlns="http://regis-web.systemsbiology.net/pepXML">\n')
        out.write(f'<msms_run_summary base_name="run_{run}" raw_data_type="mzML" raw_data="mzML">\n')
        for index, row in enumerate(rows):
            peptide, charge, scan = row["sequence"], row["charge"], row["scan"]
            neutral = (row["exp_mz"] - PROTON) * charge
            massdiff = (row["exp_mz"] - row["calc_mz"]) * charge
            protein = ("rev_" if row["decoy"] else "") + row["protein"]
            out.write(
                f'<spectrum_query start_scan="{scan}" assumed_charge="{charge}" '
                f'spectrum="run_{run}.primary.{scan}.{scan}.{charge}" end_scan="{scan}" '
                f'index="{index}" precursor_neutral_mass="{neutral:.5f}">\n<search_result>\n'
                f'<search_hit peptide="{peptide}" massdiff="{massdiff:.5f}" hit_rank="1" '
                f'num_matched_ions="{row["matched"]}" tot_num_ions="{2 * (len(peptide) - 1)}" '
                f"protein={quoteattr(protein)}>\n"
            )
            if row["mods"]:
                out.write("<modification_info>\n")
                for location, _name, delta in row["mods"]:
                    residue_mass = {
                        "G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841,
                        "T": 101.04768, "C": 103.00919, "L": 113.08406, "I": 113.08406, "N": 114.04293,
                        "D": 115.02694, "Q": 128.05858, "K": 128.09496, "E": 129.04259, "M": 131.04049,
                        "H": 137.05891, "F": 147.06841, "R": 156.10111, "Y": 163.06333, "W": 186.07931,
                    }[peptide[location - 1]]
                    out.write(f'<mod_aminoacid_mass position="{location}" mass="{residue_mass + delta:.5f}"/>\n')
                out.write("</modification_info>\n")
            out.write(
                f'<search_score name="hyperscore" value="{row["xcorr"]:.5f}"/>\n'
                '<search_score name="nextscore" value="0"/>\n'
                '<search_score name="expect" value="1"/>\n</search_hit>\n</search_result>\n</spectrum_query>\n'
            )
        out.write("</msms_run_summary>\n</msms_pipeline_analysis>\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mzid-dir", required=True)
    parser.add_argument("--spectra-dir", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--cohort", required=True, help="main_six_tool_benchmark.tsv, only used to verify cohort peptides")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    import pandas as pd

    cohort = pd.read_csv(args.cohort, sep="\t", low_memory=False)
    out = Path(args.output_dir).resolve()
    (out / "pepxml").mkdir(parents=True, exist_ok=True)
    (out / "spectra").mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        rows = list(spectrum_rows(Path(args.mzid_dir) / f"{run}.mzIdentML"))
        by_scan = {row["scan"]: row for row in rows}
        wanted = cohort[cohort["raw_file"] == f"{run}.raw"]
        for psm in wanted.itertuples(index=False):
            row = by_scan.get(int(psm.scan_number))
            if (
                row is None
                or row["decoy"]
                or row["charge"] != int(psm.charge)
                or canonical(row["sequence"], [(mod[0], mod[1]) for mod in row["mods"]])
                != psm.modified_sequence.strip("_")
            ):
                raise ValueError(f"{run} scan {psm.scan_number}: mzIdentML hit differs from the benchmark cohort")
        write_pepxml(rows, run, out / "pepxml" / f"run_{run}.pepXML")
        link(Path(args.spectra_dir) / run / f"{run}.indexed.mzML", out / "spectra" / f"run_{run}.mzML")
        print(run, "spectra", len(rows), "decoys", sum(r["decoy"] for r in rows), "cohort verified", len(wanted))
    print(write_config(out, args.threads, "Prosit_2025_intensity_22PTM", "Prosit_2025_irt_22PTM"))


if __name__ == "__main__":
    main()
