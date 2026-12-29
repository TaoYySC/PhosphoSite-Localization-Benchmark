#!/usr/bin/env python3
"""Prepare and collect author-pretrained PhosSight-DDA components.

The adapter preserves the frozen benchmark cohort and only translates its
candidate isoforms into the native AutoRT and pDeep3 formats.  Ground-truth
localization labels are never written to either model input.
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
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = DATA
PDEEP_MODEL = (
    ROOT
    / "tools/PhosSight/PhosSight-DDA/Script/pDeep3/PreTrainedPhosphoModel/transfer-phos-wb-QE.ckpt"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_sites(value: object) -> list[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [int(item) for item in text.replace(",", ";").split(";") if item]


def encode_candidate(sequence: str, phospho_site: int, oxidation_sites: list[int], other_modifications=None) -> tuple[str, str]:
    residue = sequence[phospho_site - 1]
    if residue not in "STY":
        raise ValueError(f"candidate site {phospho_site} is {residue}, not S/T/Y: {sequence}")
    numeric = list(sequence)
    numeric[phospho_site - 1] = {"S": "2", "T": "3", "Y": "4"}[residue]
    modifications = [(phospho_site, f"Phospho[{residue}]")]
    for site in oxidation_sites:
        if sequence[site - 1] != "M":
            raise ValueError(f"oxidation site {site} is not M: {sequence}")
        numeric[site - 1] = "1"
        modifications.append((site, "Oxidation[M]"))
    native_names={"Carbamidomethyl":("C","Carbamidomethyl[C]"),
        "Label:13C(6)15N(2)":("K","Label_13C(6)15N(2)[K]"),
        "Label:13C(6)15N(4)":("R","Label_13C(6)15N(4)[R]")}
    for mod in other_modifications or []:
        if mod["name"]=="Oxidation":continue
        if mod["name"] not in native_names:raise ValueError(f"unsupported fixed input modification: {mod}")
        residue,name=native_names[mod["name"]];position=int(mod["position"])
        if not 1<=position<=len(sequence) or sequence[position-1]!=residue:raise ValueError("fixed modification residue mismatch")
        modifications.append((position,name))
    modifications.sort()
    modinfo = ";".join(f"{site},{name}" for site, name in modifications)
    return "".join(numeric), modinfo


def spectrum_title(run_id: object, scan: object, charge: object) -> str:
    return f"{run_id}.{int(scan)}.{int(scan)}.{int(charge)}"


def write_holdout_mgf(psm: pd.DataFrame, run_assets: pd.DataFrame, output: Path) -> int:
    wanted: dict[str, dict[int, tuple[str, int]]] = {}
    for row in psm.itertuples(index=False):
        run_id = str(row.run_id)
        wanted.setdefault(run_id, {})[int(row.native_scan)] = (
            spectrum_title(run_id, row.native_scan, row.charge),
            int(row.charge),
        )
    asset_by_run = {
        str(row.run_id): Path(str(row.mgf_path))
        for row in run_assets.itertuples(index=False)
        if bool(row.mgf_available)
    }
    missing_runs = sorted(set(wanted) - set(asset_by_run))
    if missing_runs:
        raise ValueError(f"missing MGF assets for runs: {missing_runs}")

    found: set[tuple[str, int]] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as writer:
        for run_id in sorted(wanted):
            current: list[str] = []
            scan = None
            with asset_by_run[run_id].open(encoding="utf-8") as reader:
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
                        if scan in wanted[run_id]:
                            title, charge = wanted[run_id][scan]
                            for block_line in current:
                                if block_line.startswith("TITLE="):
                                    writer.write(f"TITLE={title}\n")
                                elif block_line.startswith("CHARGE="):
                                    writer.write(f"CHARGE={charge}+\n")
                                else:
                                    writer.write(block_line)
                            found.add((run_id, scan))
                        current = []
                        scan = None
    expected = {(run_id, scan) for run_id, scans in wanted.items() for scan in scans}
    if found != expected:
        missing = sorted(expected - found)
        raise ValueError(f"holdout MGF lost {len(missing)} spectra; first missing: {missing[:10]}")
    return len(found)


def prepare(args: argparse.Namespace) -> None:
    candidate = pd.read_csv(args.candidate_manifest, sep="\t", keep_default_na=False)
    psm = pd.read_csv(args.benchmark_psm, sep="\t", keep_default_na=False, dtype={"run_id": str})
    assets = pd.read_csv(args.run_assets, sep="\t", dtype={"run_id": str})
    if args.split != "all":
        psm = psm[psm["split"] == args.split].copy()
        candidate = candidate[candidate["split"] == args.split].copy()
    # Synthetic packages may omit run_id on candidate_manifest; derive it.
    if "run_id" not in psm.columns and "raw_file" in psm.columns:
        psm = psm.copy()
        psm["run_id"] = psm["raw_file"].astype(str).str.replace(r"\.(raw|mzML|mzXML)$", "", regex=True)
    if "run_id" not in candidate.columns:
        candidate = candidate.copy()
        if "raw_file" in candidate.columns:
            candidate["run_id"] = (
                candidate["raw_file"].astype(str).str.replace(r"\.(raw|mzML|mzXML)$", "", regex=True)
            )
        else:
            # spectrum_id = accession:raw_file:scan=N
            candidate["run_id"] = candidate["spectrum_id"].astype(str).map(
                lambda s: Path(s.split(":")[1]).stem if ":" in s else s
            )
    expected = int(psm["candidate_count"].astype(int).sum())
    if len(candidate) != expected:
        raise ValueError(f"candidate count mismatch: expected {expected}, observed {len(candidate)}")
    psm_columns = [
        "spectrum_id",
        "run_id",
        "native_scan",
        "retention_time_min",
        "charge",
        "oxidation_sites",
    ]
    candidate = candidate.merge(
        psm[psm_columns], on=["spectrum_id", "run_id", "charge"], how="inner", validate="many_to_one"
    )
    encoded = [
        encode_candidate(
            str(row.peptide_sequence),
            int(row.candidate_sites),
            parse_sites(row.oxidation_sites),
            json.loads(row.other_modifications) if hasattr(row,"other_modifications") else None,
        )
        for row in candidate.itertuples(index=False)
    ]
    candidate["isoform_sequence"] = [item[0] for item in encoded]
    candidate["pdeep_modinfo"] = [item[1] for item in encoded]
    candidate["title"] = candidate.apply(
        lambda row: spectrum_title(row.run_id, row.native_scan, row.charge), axis=1
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mapping_columns = [
        "candidate_id",
        "spectrum_id",
        "candidate_sites",
        "peptide_sequence",
        "charge",
        "run_id",
        "native_scan",
        "retention_time_min",
        "isoform_sequence",
        "pdeep_modinfo",
        "title",
    ]
    candidate[mapping_columns].to_csv(output / "candidate_inputs.tsv", sep="\t", index=False)
    candidate.rename(
        columns={"isoform_sequence": "x", "retention_time_min": "y", "candidate_id": "index"}
    )[["x", "y", "index"]].to_csv(output / "autort_input.tsv", sep="\t", index=False)
    candidate.rename(
        columns={"peptide_sequence": "peptide", "pdeep_modinfo": "modinfo", "title": "Spectrum"}
    )[["peptide", "modinfo", "charge", "Spectrum", "isoform_sequence"]].rename(
        columns={"isoform_sequence": "IsoformSequence"}
    ).to_csv(output / "pdeep3_input.tsv", sep="\t", index=False)

    cfg = "\n".join(
        [
            f"model = {PDEEP_MODEL}",
            "threads = 4",
            "predict_batch = 4096",
            "mod_no_check = Carbamidomethyl[C],Label_13C(6)15N(2)[K],Label_13C(6)15N(4)[R]",
            "mod_check = Oxidation[M],Phospho[Y],Phospho[S],Phospho[T]",
            "min_mod_check = 0",
            "max_mod_check = 3",
            "predict_instrument = QE",
            f"predict_input = {output.resolve() / 'pdeep3_input.tsv'}",
            "tune_psmlabels =",
            "test_psmlabels =",
            "",
        ]
    )
    (output / "pdeep3_zero_shot.cfg").write_text(cfg, encoding="utf-8")
    observed_mgf = output / (
        "holdout_observed.mgf" if args.split == "holdout" else f"{args.split}_observed.mgf"
    )
    spectrum_count = write_holdout_mgf(psm, assets, observed_mgf)
    metadata = {
        "split": args.split,
        "spectrum_count": int(spectrum_count),
        "candidate_count": int(len(candidate)),
        "truth_labels_written_to_model_inputs": False,
        "observed_mgf": str(observed_mgf.resolve()),
        "autort_mode": "official phosphorylation_sty pretrained ensemble, zero-shot",
        "pdeep3_mode": "official transfer-phos-wb-QE checkpoint, zero-shot",
        "pdeep3_checkpoint_index_sha256": sha256(Path(str(PDEEP_MODEL) + ".index")),
        "pdeep3_instrument": "QE",
        "pdeep3_nce": 27,
        "fixed_modification": "Explicit per-position input modifications in pdeep_modinfo; config does not add CAM",
        "variable_modifications": ["Oxidation[M]", "Phospho[S]", "Phospho[T]", "Phospho[Y]"],
    }
    (output / "preparation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def collect_autort(args: argparse.Namespace) -> None:
    mapping = pd.read_csv(args.candidate_inputs, sep="\t", keep_default_na=False)
    prediction = pd.read_csv(args.predictions, sep="\t", keep_default_na=False)
    prediction = prediction.rename(columns={prediction.columns[2]: "candidate_id"})
    required = {"candidate_id", "y", "y_pred"}
    if not required.issubset(prediction.columns):
        raise ValueError(f"AutoRT output missing columns: {sorted(required - set(prediction.columns))}")
    scored = mapping.merge(
        prediction[["candidate_id", "y", "y_pred"]], on="candidate_id", how="inner", validate="one_to_one"
    )
    if len(scored) != len(mapping):
        raise ValueError(f"AutoRT mapping lost rows: expected {len(mapping)}, observed {len(scored)}")
    observed = scored["y"].astype(float).to_numpy()
    predicted = scored["y_pred"].astype(float).to_numpy()
    scored["rt_ratio"] = np.divide(
        np.minimum(observed, predicted),
        np.maximum(observed, predicted),
        out=np.zeros(len(scored), dtype=float),
        where=np.maximum(observed, predicted) > 0,
    )
    scored[[
        "candidate_id",
        "spectrum_id",
        "candidate_sites",
        "y",
        "y_pred",
        "rt_ratio",
    ]].rename(columns={"y": "observed_rt_min", "y_pred": "predicted_rt_min"}).to_csv(
        args.output, sep="\t", index=False
    )
    print(json.dumps({"candidate_count": len(scored), "output": str(Path(args.output).resolve())}, indent=2))


def collect_pdeep(args: argparse.Namespace) -> None:
    mapping = pd.read_csv(args.candidate_inputs, sep="\t", keep_default_na=False)
    entropy = pd.read_csv(args.entropy_results, sep="\t", keep_default_na=False)
    entropy = entropy.rename(
        columns={"SpectrumName": "title", "Peptide": "peptide_sequence", "ModInfo": "pdeep_modinfo", "Charge": "charge"}
    )
    entropy["charge"] = entropy["charge"].astype(int)
    keys = ["title", "peptide_sequence", "pdeep_modinfo", "charge"]
    if entropy.duplicated(keys).any():
        raise ValueError("pDeep3 entropy output contains duplicate candidate keys")
    scored = mapping.merge(entropy, on=keys, how="inner", validate="one_to_one")
    if len(scored) != len(mapping):
        missing = mapping.merge(entropy[keys], on=keys, how="left", indicator=True)
        missing = missing[missing["_merge"] == "left_only"]
        raise ValueError(
            f"pDeep3 mapping lost rows: expected {len(mapping)}, observed {len(scored)}; "
            f"first missing IDs: {missing['candidate_id'].head(10).tolist()}"
        )
    for column in [
        "dot_product",
        "sr_dot_product",
        "spectral_contrast_angle",
        "pearson_correlation",
        "unweighted_entropy",
        "entropy",
    ]:
        scored[column] = pd.to_numeric(scored[column], errors="coerce").fillna(0.0)
    scored[[
        "candidate_id",
        "spectrum_id",
        "candidate_sites",
        "dot_product",
        "sr_dot_product",
        "spectral_contrast_angle",
        "pearson_correlation",
        "unweighted_entropy",
        "entropy",
    ]].to_csv(args.output, sep="\t", index=False)
    print(json.dumps({"candidate_count": len(scored), "output": str(Path(args.output).resolve())}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--candidate-manifest", required=True)
    prepare_parser.add_argument("--benchmark-psm", required=True)
    prepare_parser.add_argument("--run-assets", required=True)
    prepare_parser.add_argument("--output-dir", required=True)
    prepare_parser.add_argument(
        "--split", choices=["train", "validation", "holdout", "all"], default="holdout"
    )
    prepare_parser.set_defaults(func=prepare)
    autort_parser = subparsers.add_parser("collect-autort")
    autort_parser.add_argument("--candidate-inputs", required=True)
    autort_parser.add_argument("--predictions", required=True)
    autort_parser.add_argument("--output", required=True)
    autort_parser.set_defaults(func=collect_autort)
    pdeep_parser = subparsers.add_parser("collect-pdeep")
    pdeep_parser.add_argument("--candidate-inputs", required=True)
    pdeep_parser.add_argument("--entropy-results", required=True)
    pdeep_parser.add_argument("--output", required=True)
    pdeep_parser.set_defaults(func=collect_pdeep)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
