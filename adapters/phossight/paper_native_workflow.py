#!/usr/bin/env python3
"""Build PhosSight paper-native rescoring inputs from unified MSFragger runs.

The workflow is deliberately split into preparation, native model execution,
feature collection, and PIN construction.  This module never reads benchmark
localization truth while preparing model or Percolator inputs.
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
import glob
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = DATA
PDEEP_MODEL = (
    ROOT
    / "tools/PhosSight/PhosSight-DDA/Script/pDeep3/PreTrainedPhosphoModel"
    / "transfer-phos-wb-QE.ckpt"
)
MODIFICATION_RE = re.compile(
    r"(?P<position>\d+)(?P<residue>[A-Z])\((?P<mass>[-+0-9.]+)\)"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_modifications(sequence: str, value: object) -> list[tuple[int, str]]:
    text = "" if pd.isna(value) else str(value)
    modifications: list[tuple[int, str]] = []
    for match in MODIFICATION_RE.finditer(text):
        position = int(match.group("position"))
        residue = match.group("residue")
        mass = float(match.group("mass"))
        if position < 1 or position > len(sequence) or sequence[position - 1] != residue:
            raise ValueError(f"invalid modification position in {sequence}: {match.group(0)}")
        if abs(mass - 79.96633) < 0.02 and residue in "STY":
            modifications.append((position, f"Phospho[{residue}]"))
        elif abs(mass - 15.9949) < 0.02 and residue == "M":
            modifications.append((position, "Oxidation[M]"))
        elif abs(mass - 8.014199) < 0.02 and residue == "K":
            # SILAC heavy K (PXD004573 Comet library); kept for bookkeeping.
            modifications.append((position, "Label[K]"))
        elif abs(mass - 10.008269) < 0.02 and residue == "R":
            modifications.append((position, "Label[R]"))
        elif abs(mass - 57.021464) < 0.02 and residue == "C":
            modifications.append((position, "Carbamidomethyl[C]"))
        else:
            raise ValueError(f"unsupported modification in {sequence}: {match.group(0)}")
    return sorted(modifications)


def encode_sequence(
    sequence: str, modifications: list[tuple[int, str]]
) -> tuple[str, str, str]:
    numeric = list(sequence)
    detectability = list(sequence)
    modinfo: list[str] = []
    for position, name in modifications:
        residue = sequence[position - 1]
        if name.startswith("Phospho"):
            numeric[position - 1] = {"S": "2", "T": "3", "Y": "4"}[residue]
            detectability[position - 1] = residue.lower()
        elif name == "Oxidation[M]":
            numeric[position - 1] = "1"
        elif name in {"Label[K]", "Label[R]"}:
            # These exact isotope definitions exist in native pDeep's feature
            # and mass dictionaries. Preserve them in the prediction key and
            # ion mass calculation; the checkpoint itself is unchanged.
            name = "Label_13C(6)15N(2)[K]" if name=="Label[K]" else "Label_13C(6)15N(4)[R]"
        modinfo.append(f"{position},{name}")
    return "".join(numeric), "".join(detectability), ";".join(modinfo)


def title_for(run_id: str, scan: int, charge: int) -> str:
    return f"{run_id}.{scan}.{scan}.{charge}"


def rewrite_mgf(
    source: Path, output: Path, wanted: dict[int, tuple[str, int]]
) -> int:
    found: set[int] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    current: list[str] = []
    scan: int | None = None
    with source.open(encoding="utf-8") as reader, output.open("w", encoding="utf-8") as writer:
        for line in reader:
            if line.startswith("BEGIN IONS"):
                current = [line]
                scan = None
                continue
            if not current:
                continue
            current.append(line)
            if line.startswith("SCANS="):
                scan = int(line.split("=", 1)[1].strip())
            if line.startswith("END IONS"):
                if scan in wanted:
                    title, charge = wanted[scan]
                    for block_line in current:
                        if block_line.startswith("TITLE="):
                            writer.write(f"TITLE={title}\n")
                        elif block_line.startswith("CHARGE="):
                            writer.write(f"CHARGE={charge}+\n")
                        else:
                            writer.write(block_line)
                    found.add(scan)
                current = []
                scan = None
    missing = sorted(set(wanted) - found)
    if missing:
        raise ValueError(f"MGF is missing {len(missing)} selected scans; first={missing[:10]}")
    return len(found)


def prepare_run(args: argparse.Namespace) -> None:
    search = pd.read_csv(args.search_tsv, sep="\t", keep_default_na=False)
    search = search[search["hit_rank"].astype(str).eq("1")].copy()
    pin = pd.read_csv(args.pin, sep="\t", keep_default_na=False)
    if search.empty or pin.empty:
        raise ValueError("search TSV and PIN must both contain top-hit PSMs")

    search["psm_id"] = search.apply(
        lambda row: f"{args.run_id}.primary.{int(row.scannum)}.{int(row.scannum)}.{int(row.charge)}_1",
        axis=1,
    )
    if search["psm_id"].duplicated().any():
        raise ValueError("search TSV contains duplicate top-hit PSM IDs")
    if pin["SpecId"].duplicated().any():
        raise ValueError("PIN contains duplicate SpecId values")
    missing_pin = sorted(set(search["psm_id"]) - set(pin["SpecId"]))
    extra_pin = sorted(set(pin["SpecId"]) - set(search["psm_id"]))
    if missing_pin or extra_pin:
        raise ValueError(
            f"search/PIN PSM mismatch: missing_pin={len(missing_pin)}, extra_pin={len(extra_pin)}"
        )
    label_by_id = pin.set_index("SpecId")["Label"].astype(int)

    rows: list[dict[str, object]] = []
    for row in search.itertuples(index=False):
        sequence = str(row.peptide)
        modifications = parse_modifications(sequence, row.modification_info)
        numeric, detectability, modinfo = encode_sequence(sequence, modifications)
        scan = int(row.scannum)
        charge = int(row.charge)
        psm_id = str(row.psm_id)
        rows.append(
            {
                "psm_id": psm_id,
                "title": title_for(args.run_id, scan, charge),
                "run_id": args.run_id,
                "scan_number": scan,
                "charge": charge,
                "sequence": sequence,
                "modification_info": str(row.modification_info),
                "pdeep_modinfo": modinfo,
                "isoform_sequence": numeric,
                "phosdetect_peptide": detectability,
                "retention_time_min": float(row.retention_time),
                "target_decoy": "target" if int(label_by_id[psm_id]) == 1 else "decoy",
            }
        )
    frame = pd.DataFrame(rows)
    if frame["title"].duplicated().any():
        raise ValueError("top-hit table contains duplicate spectrum titles")
    if int(frame["sequence"].str.len().max()) > 53:
        raise ValueError("a peptide exceeds the official PhosDetect maximum length of 53")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "psm_mapping.tsv", sep="\t", index=False)
    frame.rename(
        columns={"isoform_sequence": "x", "retention_time_min": "y", "psm_id": "index"}
    )[["x", "y", "index"]].to_csv(output / "autort_input.tsv", sep="\t", index=False)
    frame.rename(
        columns={"sequence": "peptide", "pdeep_modinfo": "modinfo", "title": "Spectrum"}
    )[["peptide", "modinfo", "charge", "Spectrum", "isoform_sequence"]].rename(
        columns={"isoform_sequence": "IsoformSequence"}
    ).to_csv(output / "pdeep3_input.tsv", sep="\t", index=False)
    frame.rename(
        columns={"title": "Spectrum", "phosdetect_peptide": "peptide"}
    )[["Spectrum", "isoform_sequence", "peptide"]].rename(
        columns={"isoform_sequence": "IsoformSequence"}
    ).to_csv(output / "phosdetect_input.tsv", sep="\t", index=False)

    cfg = "\n".join(
        [
            f"model = {PDEEP_MODEL}",
            f"threads = {args.threads}",
            f"predict_batch = {args.predict_batch}",
            "mod_no_check = Carbamidomethyl[C],Label_13C(6)15N(2)[K],Label_13C(6)15N(4)[R]",
            "mod_check = Oxidation[M],Phospho[Y],Phospho[S],Phospho[T]",
            "min_mod_check = 0",
            "max_mod_check = 3",
            "predict_instrument = QE",
            f"predict_input = {(output / 'pdeep3_input.tsv').resolve()}",
            "tune_psmlabels =",
            "test_psmlabels =",
            "",
        ]
    )
    (output / "pdeep3_zero_shot.cfg").write_text(cfg, encoding="utf-8")
    wanted = {
        int(row.scan_number): (str(row.title), int(row.charge))
        for row in frame.itertuples(index=False)
    }
    spectrum_count = rewrite_mgf(Path(args.mgf), output / "observed.mgf", wanted)
    metadata = {
        "status": "prepared",
        "run_id": str(args.run_id),
        "psm_count": int(len(frame)),
        "target_count": int(frame["target_decoy"].eq("target").sum()),
        "decoy_count": int(frame["target_decoy"].eq("decoy").sum()),
        "spectrum_count": int(spectrum_count),
        "truth_labels_read": False,
        "feature_isomer": "MSFragger assigned top-hit peptidoform",
        "pdeep_checkpoint_index_sha256": sha256(Path(str(PDEEP_MODEL) + ".index")),
    }
    (output / "preparation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(metadata, indent=2), flush=True)


def collect_run(args: argparse.Namespace) -> None:
    mapping = pd.read_csv(args.psm_mapping, sep="\t", keep_default_na=False)
    autort = pd.read_csv(args.autort_predictions, sep="\t", keep_default_na=False)
    pdeep = pd.read_csv(args.pdeep_entropy, sep="\t", keep_default_na=False)
    detect = pd.read_csv(args.phosdetect_predictions, sep="\t", keep_default_na=False)

    autort = autort.rename(columns={autort.columns[2]: "psm_id"})
    required_autort = {"psm_id", "y", "y_pred"}
    if not required_autort.issubset(autort.columns):
        raise ValueError(f"AutoRT output lacks {sorted(required_autort - set(autort.columns))}")
    autort = autort[["psm_id", "y", "y_pred"]].copy()
    observed = pd.to_numeric(autort["y"], errors="raise").to_numpy(dtype=float)
    predicted = pd.to_numeric(autort["y_pred"], errors="raise").to_numpy(dtype=float)
    autort["ratio"] = np.divide(
        np.minimum(observed, predicted),
        np.maximum(observed, predicted),
        out=np.zeros(len(autort), dtype=float),
        where=np.maximum(observed, predicted) > 0,
    )

    pdeep = pdeep.rename(columns={"SpectrumName": "title"})
    if not {"title", "entropy"}.issubset(pdeep.columns):
        raise ValueError("pDeep3 entropy output must contain SpectrumName and entropy")
    if pdeep["title"].duplicated().any():
        raise ValueError("pDeep3 entropy output contains duplicate spectrum titles")
    pdeep = pdeep[["title", "entropy"]].rename(columns={"entropy": "similarity"})

    detect = detect.rename(columns={"Spectrum": "title", "prediction": "detectability"})
    if not {"title", "detectability"}.issubset(detect.columns):
        raise ValueError("PhosDetect output must contain Spectrum and prediction")
    if detect["title"].duplicated().any():
        raise ValueError("PhosDetect output contains duplicate spectrum titles")
    detect = detect[["title", "detectability"]]

    scored = mapping.merge(autort[["psm_id", "ratio"]], on="psm_id", validate="one_to_one")
    scored = scored.merge(pdeep, on="title", validate="one_to_one")
    scored = scored.merge(detect, on="title", validate="one_to_one")
    if len(scored) != len(mapping):
        raise ValueError(f"feature joins lost PSMs: expected {len(mapping)}, observed {len(scored)}")
    for column in ["ratio", "similarity", "detectability"]:
        scored[column] = pd.to_numeric(scored[column], errors="raise")
        if not np.isfinite(scored[column]).all():
            raise ValueError(f"non-finite values in {column}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored[["psm_id", "target_decoy", "ratio", "similarity", "detectability"]].to_csv(
        output, sep="\t", index=False
    )
    print(
        json.dumps(
            {
                "status": "collected",
                "psm_count": int(len(scored)),
                "output": str(output.resolve()),
            },
            indent=2,
        ),
        flush=True,
    )


def combine_runs(args: argparse.Namespace) -> None:
    mapping_paths = [Path(value) for value in glob.glob(args.mapping_glob)]
    # PXD000138 uses numeric run folders; synthetic DDA uses string run_ids.
    def _run_sort_key(path: Path):
        name = path.parents[1].name
        return (0, int(name)) if name.isdigit() else (1, name)

    mapping_paths.sort(key=_run_sort_key)
    if not mapping_paths:
        raise ValueError(f"no mapping files match {args.mapping_glob}")
    frames = [pd.read_csv(path, sep="\t", keep_default_na=False) for path in mapping_paths]
    frame = pd.concat(frames, ignore_index=True)
    if frame["psm_id"].duplicated().any() or frame["title"].duplicated().any():
        raise ValueError("combined run inputs contain duplicate PSM IDs or spectrum titles")
    if len(set(frame["run_id"].astype(str))) != len(mapping_paths):
        raise ValueError("combined run inputs do not contain exactly one mapping file per run")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "psm_mapping.tsv", sep="\t", index=False)
    frame.rename(
        columns={"isoform_sequence": "x", "retention_time_min": "y", "psm_id": "index"}
    )[["x", "y", "index"]].to_csv(output / "autort_input.tsv", sep="\t", index=False)
    frame.rename(
        columns={"sequence": "peptide", "pdeep_modinfo": "modinfo", "title": "Spectrum"}
    )[["peptide", "modinfo", "charge", "Spectrum", "isoform_sequence"]].rename(
        columns={"isoform_sequence": "IsoformSequence"}
    ).to_csv(output / "pdeep3_input.tsv", sep="\t", index=False)
    frame.rename(
        columns={"title": "Spectrum", "phosdetect_peptide": "peptide"}
    )[["Spectrum", "isoform_sequence", "peptide"]].rename(
        columns={"isoform_sequence": "IsoformSequence"}
    ).to_csv(output / "phosdetect_input.tsv", sep="\t", index=False)

    cfg = "\n".join(
        [
            f"model = {PDEEP_MODEL}",
            f"threads = {args.threads}",
            f"predict_batch = {args.predict_batch}",
            "mod_no_check = Carbamidomethyl[C],Label_13C(6)15N(2)[K],Label_13C(6)15N(4)[R]",
            "mod_check = Oxidation[M],Phospho[Y],Phospho[S],Phospho[T]",
            "min_mod_check = 0",
            "max_mod_check = 3",
            "predict_instrument = QE",
            f"predict_input = {(output / 'pdeep3_input.tsv').resolve()}",
            "tune_psmlabels =",
            "test_psmlabels =",
            "",
        ]
    )
    (output / "pdeep3_zero_shot.cfg").write_text(cfg, encoding="utf-8")

    mgf_paths = [path.parent / "observed.mgf" for path in mapping_paths]
    missing_mgf = [str(path) for path in mgf_paths if not path.is_file()]
    if missing_mgf:
        raise ValueError(f"missing prepared MGF files: {missing_mgf[:10]}")
    combined_mgf = output / "observed.mgf"
    with combined_mgf.open("wb") as writer:
        for path in mgf_paths:
            with path.open("rb") as reader:
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(block)

    metadata = {
        "status": "prepared",
        "run_count": int(len(mapping_paths)),
        "psm_count": int(len(frame)),
        "target_count": int(frame["target_decoy"].eq("target").sum()),
        "decoy_count": int(frame["target_decoy"].eq("decoy").sum()),
        "truth_labels_read": False,
        "feature_isomer": "MSFragger assigned top-hit peptidoform",
        "source_mapping_files": [str(path.resolve()) for path in mapping_paths],
    }
    (output / "preparation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(metadata, indent=2), flush=True)


def build_pin(args: argparse.Namespace) -> None:
    pin = pd.read_csv(args.input_pin, sep="\t", keep_default_na=False)
    feature_paths = sorted(Path(value) for value in glob.glob(args.feature_glob))
    if not feature_paths:
        raise ValueError(f"no feature files match {args.feature_glob}")
    features = pd.concat(
        [pd.read_csv(path, sep="\t", keep_default_na=False) for path in feature_paths],
        ignore_index=True,
    )
    if features["psm_id"].duplicated().any():
        raise ValueError("feature files contain duplicate PSM IDs")
    expected = set(pin["SpecId"])
    observed = set(features["psm_id"])
    if expected != observed:
        raise ValueError(
            f"PIN feature coverage mismatch: missing={len(expected - observed)}, extra={len(observed - expected)}"
        )
    merged = pin.merge(
        features[["psm_id", "ratio", "similarity", "detectability"]],
        left_on="SpecId",
        right_on="psm_id",
        how="inner",
        validate="one_to_one",
    ).drop(columns="psm_id")
    if "Peptide" not in pin.columns or "Proteins" not in pin.columns:
        raise ValueError("PIN must end with the standard Peptide and Proteins columns")
    feature_columns = ["ratio", "similarity", "detectability"]
    peptide_index = list(pin.columns).index("Peptide")
    ordered_columns = (
        list(pin.columns[:peptide_index])
        + feature_columns
        + list(pin.columns[peptide_index:])
    )
    merged = merged[ordered_columns]
    if list(merged.columns[-2:]) != ["Peptide", "Proteins"]:
        raise ValueError("PIN peptide/protein columns must remain the final two columns")
    output = Path(args.output_pin)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, sep="\t", index=False)
    metadata = {
        "status": "passed",
        "input_pin": str(Path(args.input_pin).resolve()),
        "output_pin": str(output.resolve()),
        "psm_count": int(len(merged)),
        "target_count": int(merged["Label"].astype(int).eq(1).sum()),
        "decoy_count": int(merged["Label"].astype(int).eq(-1).sum()),
        "added_features": ["ratio", "similarity", "detectability"],
        "truth_labels_read": False,
    }
    Path(str(output) + ".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(metadata, indent=2), flush=True)


def evaluate_confidence(args: argparse.Namespace) -> None:
    """Evaluate frozen paper-native confidence calls on the fixed holdout.

    Percolator is fitted without benchmark localization truth.  Truth is read
    here only after the target PSM q-values and candidate-localization
    probabilities have both been frozen.
    """

    benchmark = pd.read_csv(args.benchmark_psm, sep="\t", keep_default_na=False)
    benchmark = benchmark[benchmark["split"].eq(args.split)].copy()
    if benchmark.empty:
        raise ValueError(f"benchmark contains no PSMs for split={args.split}")
    if benchmark["spectrum_id"].duplicated().any():
        raise ValueError("benchmark split contains duplicate spectrum IDs")
    if benchmark["search_psm_id"].duplicated().any():
        raise ValueError("benchmark split contains duplicate search PSM IDs")

    localization = pd.read_csv(
        args.localization_summary, sep="\t", keep_default_na=False
    )
    required_localization = {
        "spectrum_id",
        "top_score",
        "tie_count",
        "truth_match",
    }
    if not required_localization.issubset(localization.columns):
        raise ValueError(
            "localization summary lacks "
            f"{sorted(required_localization - set(localization.columns))}"
        )
    if localization["spectrum_id"].duplicated().any():
        raise ValueError("localization summary contains duplicate spectrum IDs")
    expected_spectra = set(benchmark["spectrum_id"].astype(str))
    observed_spectra = set(localization["spectrum_id"].astype(str))
    if expected_spectra != observed_spectra:
        raise ValueError(
            "localization summary does not exactly match the fixed split: "
            f"missing={len(expected_spectra - observed_spectra)}, "
            f"extra={len(observed_spectra - expected_spectra)}"
        )

    percolator = pd.read_csv(
        args.percolator_target_psms, sep="\t", keep_default_na=False
    )
    psm_id_column = next(
        (name for name in ("PSMId", "SpecId", "psm_id") if name in percolator.columns),
        None,
    )
    q_value_column = next(
        (name for name in ("q-value", "q_value", "qvalue") if name in percolator.columns),
        None,
    )
    if psm_id_column is None or q_value_column is None:
        raise ValueError(
            "Percolator target PSM output must contain a PSM ID and q-value column; "
            f"observed={list(percolator.columns)}"
        )
    if percolator[psm_id_column].duplicated().any():
        raise ValueError("Percolator target PSM output contains duplicate PSM IDs")
    percolator[q_value_column] = pd.to_numeric(
        percolator[q_value_column], errors="raise"
    )

    calls = benchmark[["search_psm_id", "spectrum_id"]].merge(
        localization[
            ["spectrum_id", "top_score", "tie_count", "truth_match"]
        ],
        on="spectrum_id",
        validate="one_to_one",
    )
    q_values = percolator[[psm_id_column, q_value_column]].rename(
        columns={psm_id_column: "search_psm_id", q_value_column: "psm_q_value"}
    )
    calls = calls.merge(q_values, on="search_psm_id", how="left", validate="one_to_one")
    calls["top_score"] = pd.to_numeric(calls["top_score"], errors="raise")
    calls["tie_count"] = pd.to_numeric(calls["tie_count"], errors="raise").astype(int)
    calls["truth_match"] = (
        calls["truth_match"].astype(str).str.lower().map({"true": True, "false": False})
    )
    if calls["truth_match"].isna().any():
        raise ValueError("truth_match contains values other than true/false")

    calls["passes_psm_q"] = calls["psm_q_value"].le(args.psm_q_value).fillna(False)
    calls["passes_localization_probability"] = calls["top_score"].ge(
        args.localization_probability
    ) & calls["tie_count"].eq(1)
    calls["accepted"] = (
        calls["passes_psm_q"] & calls["passes_localization_probability"]
    )
    calls["accepted_correct"] = calls["accepted"] & calls["truth_match"]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    calls.to_csv(output / "holdout_confidence_calls.tsv", sep="\t", index=False)

    accepted = calls[calls["accepted"]]
    accepted_count = int(len(accepted))
    accepted_correct = int(accepted["truth_match"].sum())
    unique = calls["tie_count"].eq(1)
    metrics = {
        "status": "passed",
        "method": "PhosSight-DDA",
        "regime": "pretrained_zero_shot_full_context_percolator",
        "split": args.split,
        "fixed_cohort_psms": int(len(calls)),
        "fixed_cohort_top1_accuracy": float(calls["truth_match"].mean()),
        "fixed_cohort_correct_unique_yield": float(
            (calls["truth_match"] & unique).mean()
        ),
        "percolator_target_psms_all_context": int(len(percolator)),
        "percolator_targets_at_psm_q_threshold_all_context": int(
            percolator[q_value_column].le(args.psm_q_value).sum()
        ),
        "fixed_cohort_psms_present_in_percolator_targets": int(
            calls["psm_q_value"].notna().sum()
        ),
        "fixed_cohort_psms_passing_psm_q": int(calls["passes_psm_q"].sum()),
        "fixed_cohort_psms_passing_localization_probability": int(
            calls["passes_localization_probability"].sum()
        ),
        "accepted_fixed_cohort_psms": accepted_count,
        "accepted_correct_psms": accepted_correct,
        "accepted_empirical_true_flr": (
            float((accepted_count - accepted_correct) / accepted_count)
            if accepted_count
            else None
        ),
        "accepted_correct_yield": float(accepted_correct / len(calls)),
        "psm_q_value_threshold": float(args.psm_q_value),
        "localization_probability_threshold": float(
            args.localization_probability
        ),
        "localization_probability_source": str(
            Path(args.localization_summary).resolve()
        ),
        "percolator_target_psms_source": str(
            Path(args.percolator_target_psms).resolve()
        ),
        "truth_labels_read_during_model_or_percolator_fitting": False,
        "truth_labels_read_during_final_evaluation": True,
        "interpretation": (
            "official pretrained components with full 96-run target-decoy "
            "Percolator context; not a strictly zero-shot confidence model"
        ),
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare-run")
    prepare.add_argument("--search-tsv", required=True)
    prepare.add_argument("--pin", required=True)
    prepare.add_argument("--mgf", required=True)
    prepare.add_argument("--run-id", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--threads", type=int, default=4)
    prepare.add_argument("--predict-batch", type=int, default=4096)
    prepare.set_defaults(func=prepare_run)

    collect = sub.add_parser("collect-run")
    collect.add_argument("--psm-mapping", required=True)
    collect.add_argument("--autort-predictions", required=True)
    collect.add_argument("--pdeep-entropy", required=True)
    collect.add_argument("--phosdetect-predictions", required=True)
    collect.add_argument("--output", required=True)
    collect.set_defaults(func=collect_run)

    combine = sub.add_parser("combine-runs")
    combine.add_argument("--mapping-glob", required=True)
    combine.add_argument("--output-dir", required=True)
    combine.add_argument("--threads", type=int, default=8)
    combine.add_argument("--predict-batch", type=int, default=8192)
    combine.set_defaults(func=combine_runs)

    pin = sub.add_parser("build-pin")
    pin.add_argument("--input-pin", required=True)
    pin.add_argument("--feature-glob", required=True)
    pin.add_argument("--output-pin", required=True)
    pin.set_defaults(func=build_pin)

    evaluate = sub.add_parser("evaluate-confidence")
    evaluate.add_argument("--benchmark-psm", required=True)
    evaluate.add_argument("--localization-summary", required=True)
    evaluate.add_argument("--percolator-target-psms", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--split", default="holdout")
    evaluate.add_argument("--psm-q-value", type=float, default=0.01)
    evaluate.add_argument("--localization-probability", type=float, default=0.75)
    evaluate.set_defaults(func=evaluate_confidence)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
