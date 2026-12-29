#!/usr/bin/env python3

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
import json
from pathlib import Path

import pandas as pd

from pipelines.prepare_data.pxd000138.audit_49raw_filters import (
    infer_library_design,
    library_id_for_number,
    map_peptide_to_design,
    read_published_seed_design,
    synthetic_records,
    validate_published_design,
)

from .common import parse_modified_sequence, read_fasta, spectrum_id, sty_sites


USE_COLUMNS = [
    "Raw file",
    "Scan number",
    "Sequence",
    "Modified sequence",
    "Modifications",
    "Proteins",
    "Charge",
    "Fragmentation",
    "m/z",
    "PEP",
    "Score",
    "Delta score",
    "Matches",
    "Intensities",
    "Masses",
    "Phospho (STY)",
    "Reverse",
    "id",
]


def mgf_scans(path):
    scans = set()
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("SCANS="):
                scans.add(int(line.split("=", 1)[1]))
    return scans


def map_records(
    andromeda,
    fasta,
    mgf,
    raw_file="49",
    max_pep=0.01,
    design_table=None,
):
    data = pd.read_csv(andromeda, sep="\t", usecols=USE_COLUMNS, low_memory=False)
    data["PEP"] = pd.to_numeric(data["PEP"], errors="coerce")
    data["Phospho (STY)"] = pd.to_numeric(data["Phospho (STY)"], errors="coerce")
    run_number = int(raw_file)
    run_library_id = library_id_for_number(run_number)
    raw = data.loc[
        data["Raw file"].astype(str).eq(str(raw_file))
        & data["Fragmentation"].eq("HCD")
        & data["Phospho (STY)"].eq(1)
        & data["Sequence"].fillna("").map(lambda value: len(sty_sites(value)) >= 2)
    ].copy()
    scans_in_mgf = mgf_scans(mgf)
    fasta_records = read_fasta(fasta)
    libraries = synthetic_records(fasta_records)
    designs = {
        library_id: infer_library_design(library_id, sequence)
        for library_id, sequence in libraries.items()
    }
    design_table_path = Path(design_table) if design_table else (
        Path(fasta).parent
        / "41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
    )
    published = read_published_seed_design(design_table_path)
    validate_published_design(published, libraries, designs)
    psm_rows = []
    truth_rows = []
    excluded = []
    source_rows = {}
    sequence_matched_count = 0
    for _, row in raw.sort_values(["Scan number", "PEP"]).iterrows():
        scan = int(row["Scan number"])
        sid = spectrum_id("PXD000138", "{}.raw".format(raw_file), scan)
        reverse = str(row["Reverse"] or "").strip() == "+"
        mapping = map_peptide_to_design(row["Sequence"], libraries, designs)
        run_sites = mapping["record_sites"].get(run_library_id, [])
        sequence_match = run_library_id in mapping["sequence_records"]
        sequence_matched_count += int(sequence_match)
        if reverse:
            excluded.append(
                {
                    "spectrum_id": sid,
                    "reason_code": "REVERSE_OR_DECOY",
                    "detail": str(row["Proteins"] or ""),
                }
            )
            continue
        if not sequence_match:
            excluded.append(
                {
                    "spectrum_id": sid,
                    "reason_code": "NOT_IN_ACTUAL_RUN_LIBRARY",
                    "detail": run_library_id,
                }
            )
            continue
        if len(run_sites) != 1:
            reason = (
                "peptide_does_not_cover_run_library_design_site"
                if not run_sites
                else "run_library_occurrences_imply_multiple_local_design_sites"
            )
            excluded.append(
                {
                    "spectrum_id": sid,
                    "reason_code": "SYNTHETIC_TRUTH_NOT_UNIQUE",
                    "detail": reason,
                }
            )
            continue
        if pd.isna(row["PEP"]) or row["PEP"] > max_pep:
            excluded.append(
                {
                    "spectrum_id": sid,
                    "reason_code": "LOW_PSM_CONFIDENCE",
                    "detail": "PEP>{}".format(max_pep),
                }
            )
            continue
        if scan not in scans_in_mgf:
            excluded.append(
                {
                    "spectrum_id": sid,
                    "reason_code": "MISSING_SCAN",
                    "detail": str(mgf),
                }
            )
            continue
        try:
            decoration, engine_sites = parse_modified_sequence(
                row["Modified sequence"], row["Sequence"]
            )
        except ValueError as error:
            excluded.append(
                {
                    "spectrum_id": sid,
                    "reason_code": "UNSUPPORTED_MOD",
                    "detail": str(error),
                }
            )
            continue
        true_sites = run_sites
        candidate_sites = sty_sites(row["Sequence"])
        psm_rows.append(
            {
                "dataset": "PXD000138",
                "raw_file": "{}.raw".format(raw_file),
                "native_scan": scan,
                "spectrum_id": sid,
                "peptide_sequence": row["Sequence"],
                "charge": int(row["Charge"]),
                "precursor_mz": float(row["m/z"]),
                "n_phospho": 1,
                "other_modifications": json.dumps(
                    [index + 1 for index, value in enumerate(decoration) if value in {2, 3, 4}]
                ),
                "candidate_sites": ";".join(map(str, candidate_sites)),
                "fragmentation": row["Fragmentation"],
                "collision_energy": "",
                "psm_score": float(row["Score"]),
                "psm_qvalue": "",
                "search_engine": "Andromeda",
                "search_result_id": int(row["id"]),
                "source_spectrum_file": str(Path(mgf).resolve()),
                "processing_status": "eligible_mapping",
                "processing_reason": "PEP threshold; q-value unavailable in source table",
            }
        )
        truth_rows.append(
            {
                "spectrum_id": sid,
                "true_sites": ";".join(map(str, true_sites)),
                "truth_status": "unique",
                "truth_source": "{};{}".format(
                    Path(design_table_path).resolve(), Path(fasta).resolve()
                ),
                "library_id": run_library_id,
                "design_record_id": "published_library_{}".format(run_number),
                "truth_mapping_rule": (
                    "sequence match to actual injected library; published synthetic "
                    "design site projected into peptide coordinates"
                ),
                "truth_conflict_reason": (
                    ""
                    if engine_sites == true_sites
                    else "ANDROMEDA_SITE_DISAGREES_WITH_DESIGN"
                ),
            }
        )
        source_rows[sid] = {
            key: (None if pd.isna(row[key]) else row[key]) for key in USE_COLUMNS
        }
        source_rows[sid]["engine_phospho_sites"] = engine_sites
        source_rows[sid]["design_phospho_sites"] = true_sites
        source_rows[sid]["base_decoration"] = decoration
        source_rows[sid]["run_library_id"] = run_library_id
        source_rows[sid]["protein_label_agrees_with_run_library"] = (
            run_library_id in str(row["Proteins"] or "")
        )
    return (
        pd.DataFrame(psm_rows),
        pd.DataFrame(truth_rows),
        pd.DataFrame(excluded),
        source_rows,
        sequence_matched_count,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Map PXD000138 scans to the actual run-specific synthetic design"
    )
    parser.add_argument("--andromeda", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--mgf", required=True)
    parser.add_argument("--raw-file", default="49")
    parser.add_argument("--max-pep", type=float, default=0.01)
    parser.add_argument("--design-table")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    psm, truth, excluded, source, broad_count = map_records(
        args.andromeda,
        args.fasta,
        args.mgf,
        args.raw_file,
        args.max_pep,
        args.design_table,
    )
    psm.to_csv(output / "pilot_psm.tsv", sep="\t", index=False)
    truth.to_csv(output / "pilot_truth.tsv", sep="\t", index=False)
    excluded.to_csv(output / "excluded.tsv", sep="\t", index=False)
    (output / "mapped_source_rows.json").write_text(
        json.dumps(source, indent=2, default=str) + "\n", encoding="ascii"
    )
    qc = pd.DataFrame(
        [
            ("raw_hcd_run_library_sequence_matched_mono_multisty", broad_count),
            ("pep_pass_and_unique_truth", len(psm)),
            ("truth_unique", int((truth["truth_status"] == "unique").sum())),
            ("truth_engine_conflict", int(truth["truth_conflict_reason"].ne("").sum())),
            ("excluded", len(excluded)),
        ],
        columns=["metric", "value"],
    )
    qc.to_csv(output.parent / "reports" / "mapping_qc.tsv", sep="\t", index=False)
    print(qc.to_string(index=False))


if __name__ == "__main__":
    main()
