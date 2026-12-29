#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    ION_SCHEMA,
    MATCH_RE,
    annotation_to_channel,
    decoration_for_candidate,
    normalize_ions,
    theoretical_fragment_mz,
)


def build_ion_matrix(record, decoration, fragment_tolerance_ppm=50.0):
    sequence = record["Sequence"]
    annotations = str(record.get("Matches") or "").split(";")
    intensity_values = str(record.get("Intensities") or "").split(";")
    mass_values = str(record.get("Masses") or "").split(";")
    if not (len(annotations) == len(intensity_values) == len(mass_values)):
        raise ValueError("annotation, intensity, and mass counts differ")
    matrix = np.zeros((len(sequence) - 1, len(ION_SCHEMA)), dtype=np.float32)
    mapped = 0
    unsupported = 0
    duplicates = 0
    mass_errors_ppm = []
    mass_mismatches = 0
    for annotation, intensity_text, mass_text in zip(annotations, intensity_values, mass_values):
        location = annotation_to_channel(annotation, len(sequence))
        if location is None:
            unsupported += 1
            continue
        row, column, _ = location
        intensity = float(intensity_text)
        if not np.isfinite(intensity) or intensity < 0:
            raise ValueError("invalid fragment intensity")
        if matrix[row, column] != 0:
            duplicates += 1
        matrix[row, column] = max(matrix[row, column], intensity)
        parsed = MATCH_RE.match(annotation)
        observed_mz = float(mass_text)
        theoretical_mz = theoretical_fragment_mz(
            sequence,
            decoration,
            parsed.group("series"),
            int(parsed.group("number")),
            int(parsed.group("charge") or 1),
            parsed.group("loss"),
        )
        error_ppm = (observed_mz - theoretical_mz) / theoretical_mz * 1e6
        mass_errors_ppm.append(error_ppm)
        if abs(error_ppm) > fragment_tolerance_ppm:
            mass_mismatches += 1
        mapped += 1
    normalize_ions(matrix)
    if mass_mismatches:
        raise ValueError(
            "{} fragment annotations exceed {} ppm".format(
                mass_mismatches, fragment_tolerance_ppm
            )
        )
    max_abs_error = max((abs(value) for value in mass_errors_ppm), default=0.0)
    return matrix, mapped, unsupported, duplicates, max_abs_error


def convert(mapped_source_path, psm_path, truth_path, output_dir, report_dir):
    source = json.loads(Path(mapped_source_path).read_text(encoding="ascii"))
    psm = pd.read_csv(psm_path, sep="\t")
    truth = pd.read_csv(truth_path, sep="\t")
    truth_by_id = truth.set_index("spectrum_id").to_dict(orient="index")
    records = []
    matrices = []
    ids = []
    qc_rows = []
    for row in psm.to_dict(orient="records"):
        sid = row["spectrum_id"]
        item = source[sid]
        true_sites = [int(value) for value in str(truth_by_id[sid]["true_sites"]).split(";")]
        engine_sites = [int(value) for value in item["engine_phospho_sites"]]
        if engine_sites != true_sites:
            qc_rows.append(
                {
                    "spectrum_id": sid,
                    "status": "excluded",
                    "reason_code": "ANNOTATION_LOCALIZATION_CONFLICT",
                    "mapped_fragments": 0,
                    "unsupported_fragments": 0,
                    "duplicate_channels": 0,
                    "nonzero_channels": 0,
                }
            )
            continue
        try:
            decoration = decoration_for_candidate(
                item["Sequence"], item["base_decoration"], true_sites
            )
            matrix, mapped, unsupported, duplicates, max_abs_error = build_ion_matrix(
                item, decoration
            )
        except ValueError as error:
            qc_rows.append(
                {
                    "spectrum_id": sid,
                    "status": "excluded",
                    "reason_code": str(error),
                    "mapped_fragments": 0,
                    "unsupported_fragments": 0,
                    "duplicate_channels": 0,
                    "nonzero_channels": 0,
                    "max_abs_mass_error_ppm": "",
                }
            )
            continue
        record = {
            "spectrum_id": sid,
            "sequence": item["Sequence"],
            "decoration": decoration,
            "charge": int(item["Charge"]),
            "ions": matrix.tolist(),
            "irt": 0.0,
            "group_id": item["Sequence"],
            "source_search_result_id": int(item["id"]),
        }
        records.append(record)
        matrices.append(matrix)
        ids.append(sid)
        qc_rows.append(
            {
                "spectrum_id": sid,
                "status": "success",
                "reason_code": "",
                "mapped_fragments": mapped,
                "unsupported_fragments": unsupported,
                "duplicate_channels": duplicates,
                "nonzero_channels": int(np.count_nonzero(matrix)),
                "max_abs_mass_error_ppm": max_abs_error,
            }
        )
    output = Path(output_dir)
    reports = Path(report_dir)
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    (output / "pilot_deepflr.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="ascii"
    )
    np.savez_compressed(
        output / "pilot_ions.npz",
        spectrum_id=np.asarray(ids, dtype=object),
        ions=np.asarray(matrices, dtype=object),
    )
    schema = {
        "channel_count": len(ION_SCHEMA),
        "channels": ION_SCHEMA,
        "row_index": "b_n -> n-1; y_n -> peptide_length-n-1",
        "intensity_preprocessing": "per-spectrum max normalization then log2(1+x)",
        "source": "tools/DeepFLR/matrixwithdict.py",
    }
    (output / "ion_schema.json").write_text(
        json.dumps(schema, indent=2) + "\n", encoding="ascii"
    )
    pd.DataFrame(qc_rows).to_csv(reports / "ion_qc.tsv", sep="\t", index=False)
    summary = {
        "mapped_psms": len(psm),
        "label_success": len(records),
        "label_excluded": len(psm) - len(records),
        "matrix_shapes": [list(matrix.shape) for matrix in matrices],
    }
    (reports / "label_conversion_tests.txt").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="ascii"
    )
    return records, qc_rows


def main():
    parser = argparse.ArgumentParser(description="Build scan-level DeepFLR 36-channel labels")
    parser.add_argument("--mapped-source", required=True)
    parser.add_argument("--psm", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()
    records, _ = convert(
        args.mapped_source, args.psm, args.truth, args.output_dir, args.report_dir
    )
    print("wrote {} scan-level labels".format(len(records)))


if __name__ == "__main__":
    main()
