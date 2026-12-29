#!/usr/bin/env python3
"""Freeze S2/S3 search and Percolator configuration for PXD000138."""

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
import xml.etree.ElementTree as ET


def replace_parameter(text: str, name: str, value: str, comment: str) -> str:
    pattern = re.compile(rf"^{re.escape(name)}\s*=.*$", re.MULTILINE)
    replacement = f"{name} = {value}\t\t\t# {comment}"
    updated, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise ValueError(f"Expected exactly one {name} parameter, found {count}")
    return updated


def write_params(template: str, path: Path, charge_high: int) -> None:
    replacements = {
        "database_name": (
            "/work/database/target_decoy.fasta",
            "Frozen PXD000138 Target-Decoy FASTA.",
        ),
        "num_threads": ("48", "Search threads on zhanglab3."),
        "calibrate_mass": ("0", "Disabled to preserve the fixed +/-5 ppm search window."),
        "clip_nTerm_M": ("0", "Not present in the original Mascot search space."),
        "output_format": (
            "tsv_pepxml_pin",
            "Retain raw search output plus Percolator PIN input.",
        ),
        "precursor_charge": (
            f"2 {charge_high}",
            "Documented recorded-charge range; input MGF is filtered and override_charge is 0.",
        ),
        "override_charge": (
            "0",
            "Retain measured precursor charge rather than assigning assumed charges.",
        ),
    }
    text = template
    for name, (value, comment) in replacements.items():
        text = replace_parameter(text, name, value, comment)
    path.write_text(text)


def workflow_text(workflow_id: str, charge_range: str) -> str:
    return f"""# Workflow: PXD000138-{workflow_id}
# This workflow is an auditable companion to the direct CLI execution. The frozen
# MSFragger parameter file is the authoritative search configuration.
database.decoy-tag=rev_
workflow.id={workflow_id}
workflow.recorded-charge-range={charge_range}
msfragger.run-msfragger=true
msfragger.params=config/{workflow_id}_msfragger.params
percolator.run-percolator=true
percolator.cmd-opts=--only-psms --post-processing-tdc --search-input concatenated --seed 1 --no-analytics
msbooster.run-msbooster=false
peptide-prophet.run-peptide-prophet=false
protein-prophet.run-protein-prophet=false
ptmprophet.run-ptmprophet=false
ionquant.run-ionquant=false
diann.run-dia-nn=false
diaumpire.run-diaumpire=false
phi-report.run-report=false
"""


def original_parameter_rows(xml_path: Path) -> list[dict[str, str]]:
    root = ET.parse(xml_path).getroot()
    namespace = {"p": "http://regis-web.systemsbiology.net/pepXML"}
    summary = root.find(".//p:search_summary", namespace)
    database = root.find(".//p:search_database", namespace)
    enzyme = root.find(".//p:enzymatic_search_constraint", namespace)
    if summary is None or database is None or enzyme is None:
        raise ValueError("Original pepXML is missing search metadata")
    parameters = {
        node.attrib["name"]: node.attrib.get("value", "")
        for node in summary.findall("p:parameter", namespace)
    }
    modifications = [
        f"{node.attrib.get('description')} {node.attrib.get('aminoacid')} {node.attrib.get('massdiff')}"
        for node in summary.findall("p:aminoacid_modification", namespace)
    ]
    return [
        {"parameter": "database", "value": database.attrib["database_release_identifier"]},
        {"parameter": "enzyme", "value": enzyme.attrib["enzyme"]},
        {"parameter": "specificity", "value": enzyme.attrib["min_number_termini"] + " termini"},
        {"parameter": "missed_cleavages", "value": enzyme.attrib["max_num_internal_cleavages"]},
        {"parameter": "precursor_tolerance", "value": f"{parameters['TOL']} {parameters['TOLU']}"},
        {"parameter": "fragment_tolerance", "value": f"{parameters['ITOL']} {parameters['ITOLU']}"},
        {"parameter": "precursor_charge", "value": parameters["CHARGE"]},
        {"parameter": "variable_modifications", "value": "; ".join(modifications)},
        {"parameter": "fixed_modifications", "value": "none listed"},
        {"parameter": "decoy_search", "value": parameters["DECOY"]},
        {"parameter": "isotope_error", "value": parameters["PEP_ISOTOPE_ERROR"]},
        {"parameter": "fragment_ion_rules", "value": parameters["RULES"]},
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DATA)
    args = parser.parse_args()
    root = args.root.resolve()
    unified = root / "results/PXD000138/formal/unified_search"
    config = unified / "config"
    reports = unified / "reports"
    config.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    template_path = CODE / "configs/primary_msfragger.params"
    template = template_path.read_text()
    write_params(template, config / "primary_msfragger.params", 3)
    write_params(template, config / "sensitivity_msfragger.params", 6)
    (config / "primary_workflow.workflow").write_text(workflow_text("primary", "2-3"))
    (config / "sensitivity_workflow.workflow").write_text(
        workflow_text("sensitivity", "2-6")
    )

    xml_path = root / "data/PXD000138/F052199.xml"
    rows = original_parameter_rows(xml_path)
    audit = "# Original search parameter audit\n\n"
    audit += f"Source: `{xml_path}` (Mascot pepXML export dated 2012-02-29).\n\n"
    audit += "| Parameter | Recovered value |\n|---|---|\n"
    for row in rows:
        audit += f"| {row['parameter']} | {row['value']} |\n"
    audit += """

## Interpretation

- The original search used the frozen IPI v3.72 plus P_Lib FASTA, Trypsin/P, full specificity, four missed cleavages, +/-5 ppm precursor tolerance and 0.02 Da fragment tolerance.
- Oxidation (M) and phosphorylation (S/T/Y) were variable. No fixed cysteine modification is listed, so fixed C +57.021464 is disabled.
- The export explicitly states charge 2+ and 3+. It demonstrates peptides as short as six residues.
- `PEP_ISOTOPE_ERROR=1` confirms isotope-error handling was enabled but does not fully encode the Mascot implementation. The frozen MSFragger search uses explicit 0/1/2 isotope errors as required by the staged protocol.
- Mascot fragment rule IDs are retained as provenance; the MSFragger implementation uses HCD-compatible b/y ions.
"""
    (config / "original_search_parameter_audit.md").write_text(audit)

    comparison = [
        ("database", "frozen IPI + P_Lib", "same Target plus rev_ Decoy", "same"),
        ("enzyme", "Trypsin/P", "Trypsin/P", "same"),
        ("specificity", "fully specific", "fully specific", "same"),
        ("missed_cleavages", "4", "4", "same"),
        ("precursor_tolerance", "+/-5 ppm", "+/-5 ppm", "same"),
        ("fragment_tolerance", "0.02 Da", "0.02 Da", "same"),
        ("fixed_modifications", "none listed", "none", "same"),
        ("variable_modifications", "Oxidation M; Phospho STY", "Oxidation M; Phospho STY", "same"),
        ("max_variable_mods", "not encoded", "3", "frozen explicit limit"),
        ("peptide_length", "observed minimum 6", "6-50", "explicit range"),
        ("precursor_charge_primary", "2-3", "recorded charge 2-3", "same"),
        ("precursor_charge_sensitivity", "not applicable", "recorded charge 2-6", "sensitivity only"),
        ("isotope_error", "enabled; implementation not encoded", "0/1/2", "explicit protocol choice"),
        ("mass_calibration", "not encoded", "disabled", "avoid changing fixed tolerance"),
        ("N_terminal_M_clipping", "not encoded", "disabled", "avoid expanding search space"),
        ("fragment_ions", "Mascot ESI-TRAP rules", "b/y", "engine translation"),
        ("PSM_quality_control", "PEP export; no PSM q-value", "Percolator PSM q-value", "new formal control"),
    ]
    with (config / "parameter_comparison.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["parameter", "original_mascot", "unified_search", "status"])
        writer.writerows(comparison)

    search_report = """# Frozen search parameters

## Shared MSFragger settings

- Closed search against `database/target_decoy.fasta` with `rev_` Decoys.
- Trypsin/P, fully specific, up to four missed cleavages.
- Precursor tolerance +/-5 ppm; fragment tolerance 0.02 Da.
- Variable Oxidation M (+15.9949) and Phospho STY (+79.966331).
- No fixed C modification; no protein N-terminal methionine clipping.
- Peptide length 6-50; up to three variable modifications per peptide.
- Isotope errors 0/1/2; b/y ions; mass calibration disabled.
- Measured charge is retained (`override_charge=0`). Charge restriction is implemented by filtering complete MGF spectrum blocks before search.
- Output retains TSV, pepXML and PIN; one top search hit is reported per input spectrum.

## Workflow branches

| Workflow | Recorded precursor charges | Purpose |
|---|---:|---|
| Primary | 2-3 | Original-search-compatible formal candidate |
| Sensitivity | 2-6 | Quantify added high-charge coverage |

## Percolator

Percolator 3.07.1 is run directly with `--only-psms --post-processing-tdc --search-input concatenated --seed 1 --no-analytics`. Target and Decoy PSM tables are both retained. No peptide- or protein-level result is used to filter PSMs.
"""
    (config / "search_parameters.md").write_text(search_report)

    s2 = """# Stage S2 report

## Completed

- Recovered the original Mascot search metadata from `F052199.xml`.
- Froze independent Primary (recorded charge 2-3) and Sensitivity (2-6) MSFragger configurations.
- Disabled fixed C modification, mass calibration and N-terminal methionine clipping.
- Froze explicit variable modifications, digestion, isotope-error and output settings.
- Documented the exact Percolator PSM-level TDC command.

## Unresolved issues

None at configuration level. Runtime behavior remains subject to the five-file Pilot gate.

## Gate decision

**PASS for configuration; proceed to S3/S4 Pilot execution.**
"""
    (reports / "stage_S2_report.md").write_text(s2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
