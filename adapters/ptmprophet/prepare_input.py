#!/usr/bin/env python3
"""Create a canonical, truth-independent pepXML input for PTMProphet."""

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
import math
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from adapters.ptmprophet.common import (
    OXIDATION_MASS,
    PHOSPHO_MASS,
    PROTON_MASS,
    RESIDUE_MASSES,
    modified_peptide,
    neutral_mass,
    nonphospho_deltas,
    parse_other_modifications,
    parse_positions,
    read_tsv,
    write_tsv,
)


PEPXML_NS = "http://regis-web.systemsbiology.net/pepXML"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"

MAPPING_FIELDS = [
    "spectrum_id",
    "spectrum_name",
    "native_scan",
    "peptide_sequence",
    "charge",
    "n_phospho",
    "candidate_sites",
    "candidate_combination_count",
    "initial_phospho_sites",
    "initial_modified_peptide",
]

COVERAGE_FIELDS = [
    "spectrum_id",
    "native_scan",
    "peptide_sequence",
    "n_phospho",
    "candidate_site_count",
    "candidate_combination_count",
    "status",
    "reason_code",
    "detail",
]


def tag(name: str) -> str:
    return f"{{{PEPXML_NS}}}{name}"


def validate_row(row: dict[str, str]) -> dict:
    sequence = row["peptide_sequence"]
    candidate_sites = parse_positions(row["candidate_sites"])
    all_sty = tuple(index for index, aa in enumerate(sequence, 1) if aa in "STY")
    n_phospho = int(row["n_phospho"])
    combination_count = (
        math.comb(len(candidate_sites), n_phospho)
        if 0 <= n_phospho <= len(candidate_sites)
        else 0
    )
    result = {
        "row": row,
        "spectrum_id": row["spectrum_id"],
        "native_scan": int(row["native_scan"]),
        "peptide_sequence": sequence,
        "n_phospho": n_phospho,
        "candidate_sites": candidate_sites,
        "candidate_site_count": len(candidate_sites),
        "candidate_combination_count": combination_count,
        "status": "ready",
        "reason_code": "",
        "detail": "",
    }
    if not sequence or not re.fullmatch(r"[A-Z]+", sequence):
        result.update(status="unsupported", reason_code="INVALID_SEQUENCE")
    elif candidate_sites != all_sty:
        result.update(
            status="unsupported",
            reason_code="CANDIDATE_SPACE_NOT_ALL_STY",
            detail="PTMProphet override localizes across all STY residues",
        )
    elif n_phospho <= 0 or n_phospho > len(candidate_sites):
        result.update(status="unsupported", reason_code="INVALID_PHOSPHO_COUNT")
    return result


def add_modification_info(
    search_hit: ET.Element,
    sequence: str,
    phospho_sites: tuple[int, ...],
    other_modifications: list[tuple[int, str]],
) -> str:
    annotated = modified_peptide(sequence, phospho_sites, other_modifications)
    node = ET.SubElement(
        search_hit,
        tag("modification_info"),
        modified_peptide=annotated,
    )
    other = nonphospho_deltas(sequence,other_modifications)
    for position in sorted(set(phospho_sites) | set(other)):
        aa = sequence[position - 1]
        delta = PHOSPHO_MASS if position in phospho_sites else other[position]
        ET.SubElement(
            node,
            tag("mod_aminoacid_mass"),
            position=str(position),
            mass=f"{RESIDUE_MASSES[aa] + delta:.6f}",
        )
    return annotated


def prepare(args: argparse.Namespace) -> None:
    rows = read_tsv(args.manifest)
    if not rows:
        raise ValueError("manifest is empty")
    spectrum_ids = [row["spectrum_id"] for row in rows]
    if len(spectrum_ids) != len(set(spectrum_ids)):
        raise ValueError("manifest contains duplicate spectrum_id values")

    mzml = args.mzml.resolve()
    if not mzml.is_file():
        raise FileNotFoundError(mzml)
    if mzml.suffix.lower() != ".mzml":
        raise ValueError("PTMProphet benchmark input must use mzML")

    validated = [validate_row(row) for row in rows]
    ready_records = []
    for item in validated:
        if item["status"] != "ready":
            continue
        try:
            other_mods = parse_other_modifications(item["row"]["other_modifications"])
            initial_sites = item["candidate_sites"][: item["n_phospho"]]
            calculated_mass = neutral_mass(
                item["peptide_sequence"], initial_sites, other_mods
            )
        except (KeyError, TypeError, ValueError) as error:
            item.update(
                status="unsupported",
                reason_code="UNSUPPORTED_MODIFICATION",
                detail=str(error),
            )
            continue
        ready_records.append((item, other_mods, initial_sites, calculated_mass))
    if not ready_records:
        raise RuntimeError("no PSM is eligible for PTMProphet input")

    ET.register_namespace("", PEPXML_NS)
    ET.register_namespace("xsi", XSI_NS)
    root = ET.Element(
        tag("msms_pipeline_analysis"),
        {
            f"{{{XSI_NS}}}schemaLocation": (
                f"{PEPXML_NS} http://regis-web.systemsbiology.net/pepXML/pepXML_v120.xsd"
            ),
            "date": args.analysis_date,
            "summary_xml": str(args.output.resolve()),
        },
    )
    base_name = str(mzml.with_suffix(""))
    run = ET.SubElement(
        root,
        tag("msms_run_summary"),
        base_name=base_name,
        raw_data_type="raw",
        raw_data=".mzML",
    )
    enzyme = ET.SubElement(run, tag("sample_enzyme"), name="nonspecific")
    ET.SubElement(enzyme, tag("specificity"), cut="", no_cut="", sense="C")
    search = ET.SubElement(
        run,
        tag("search_summary"),
        base_name=base_name,
        search_engine="benchmark-frozen-psm",
        precursor_mass_type="monoisotopic",
        fragment_mass_type="monoisotopic",
        out_data_type="",
        out_data="",
        search_id="1",
    )
    ET.SubElement(search, tag("search_database"), local_path="benchmark", type="AA")
    ET.SubElement(
        search,
        tag("enzymatic_search_constraint"),
        enzyme="nonspecific",
        max_num_internal_cleavages="100",
        min_number_termini="0",
    )
    for aa in "STY":
        ET.SubElement(
            search,
            tag("aminoacid_modification"),
            aminoacid=aa,
            massdiff=f"{PHOSPHO_MASS:.6f}",
            mass=f"{RESIDUE_MASSES[aa] + PHOSPHO_MASS:.6f}",
            variable="Y",
            binary="N",
            description="Phosphorylation",
        )
    ET.SubElement(
        search,
        tag("aminoacid_modification"),
        aminoacid="M",
        massdiff=f"{OXIDATION_MASS:.6f}",
        mass=f"{RESIDUE_MASSES['M'] + OXIDATION_MASS:.6f}",
        variable="Y",
        binary="N",
        description="Oxidation",
    )
    ET.SubElement(search, tag("parameter"), name="fragmentation", value="HCD")
    # Fixed per-input chemistry is encoded in each hit; these declarations tell
    # the native reader the mass definitions without asking it to localize them.
    for aa,delta,name in [("C",57.021464,"Carbamidomethyl"),("K",8.014199,"HeavyK"),("R",10.008269,"HeavyR")]:
        ET.SubElement(search,tag("aminoacid_modification"),aminoacid=aa,massdiff=f"{delta:.6f}",
            mass=f"{RESIDUE_MASSES[aa]+delta:.6f}",variable="Y",binary="N",description=name)

    mapping_rows = []
    run_name = mzml.stem.removesuffix(".indexed")
    for index, (item, other_mods, initial_sites, calculated_mass) in enumerate(
        ready_records, 1
    ):
        row = item["row"]
        scan = item["native_scan"]
        charge = int(float(row["charge"]))
        spectrum_name = f"{run_name}.{scan}.{scan}.{charge}"
        precursor_mz = (row.get("precursor_mz") or "").strip()
        if precursor_mz:
            observed_neutral_mass = float(precursor_mz) * charge - charge * PROTON_MASS
        else:
            # Fall back to theoretical peptide mass when search table omitted m/z.
            observed_neutral_mass = float(calculated_mass)
        query = ET.SubElement(
            run,
            tag("spectrum_query"),
            spectrum=spectrum_name,
            start_scan=str(scan),
            end_scan=str(scan),
            precursor_neutral_mass=f"{observed_neutral_mass:.8f}",
            assumed_charge=str(charge),
            index=str(index),
        )
        result = ET.SubElement(query, tag("search_result"), search_id="1")
        hit = ET.SubElement(
            result,
            tag("search_hit"),
            hit_rank="1",
            peptide=item["peptide_sequence"],
            peptide_prev_aa="-",
            peptide_next_aa="-",
            protein="BENCHMARK_FROZEN_PSM",
            num_tot_proteins="1",
            num_matched_ions="0",
            tot_num_ions="0",
            calc_neutral_pep_mass=f"{calculated_mass:.8f}",
            massdiff=f"{observed_neutral_mass - calculated_mass:+.8f}",
            num_tol_term="0",
            num_missed_cleavages="0",
            is_rejected="0",
        )
        annotated = add_modification_info(
            hit, item["peptide_sequence"], initial_sites, other_mods
        )
        ET.SubElement(hit, tag("search_score"), name="benchmark_score", value="1")
        analysis = ET.SubElement(hit, tag("analysis_result"), analysis="peptideprophet")
        ET.SubElement(
            analysis,
            tag("peptideprophet_result"),
            probability="1.0",
            all_ntt_prob="(1.0,1.0,1.0)",
        )
        mapping_rows.append(
            {
                "spectrum_id": item["spectrum_id"],
                "spectrum_name": spectrum_name,
                "native_scan": scan,
                "peptide_sequence": item["peptide_sequence"],
                "charge": charge,
                "n_phospho": item["n_phospho"],
                "candidate_sites": ";".join(map(str, item["candidate_sites"])),
                "candidate_combination_count": item["candidate_combination_count"],
                "initial_phospho_sites": ";".join(map(str, initial_sites)),
                "initial_modified_peptide": annotated,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(args.output, encoding="utf-8", xml_declaration=True)
    write_tsv(args.output.parent / "input_mapping.tsv", mapping_rows, MAPPING_FIELDS)
    write_tsv(
        args.output.parent / "input_coverage.tsv",
        validated,
        COVERAGE_FIELDS,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mzml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-date", default="1970-01-01T00:00:00Z")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
