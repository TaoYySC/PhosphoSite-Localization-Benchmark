#!/usr/bin/env python3
"""Prepare a native Prosit-22PTM/Oktoberfest localization run (Nature Methods Fig. 4a).

Faithful to the published pipeline: unfiltered MSFragger pepXML (top-1 PSM per
spectrum, no FDR filtering) is given to the Oktoberfest paper snapshot
(commit 3e0ddcc, Zenodo 23797080). Oktoberfest generates every phospho isomer,
predicts them with Prosit-22PTM, calibrates the collision energy per raw file,
computes the localization features and lets Percolator return PEP values from
which the localization probability is derived. No ground truth is read here.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def link(target: Path, name: Path) -> None:
    if name.is_symlink() or name.exists():
        name.unlink()
    name.symlink_to(target.resolve())


def rewrite_pepxml(source: Path, target: Path, run: str) -> None:
    """Copy a pepXML, prefixing the spectrum run id with "run_".

    Purely numeric run ids are parsed as integers by the pepXML reader and cannot
    be merged with the mzML file names. Only the spectrum identifiers change.
    """
    pattern = re.compile(rf'(spectrum=")({re.escape(run)}\.)')
    with source.open("r", encoding="utf-8") as src, target.open("w", encoding="utf-8") as dst:
        for line in src:
            dst.write(pattern.sub(r"\1run_\2", line))


def write_config(out: Path, threads: int, intensity_model: str, irt_model: str) -> Path:
    pep_out = out / "pepxml"
    spec_out = out / "spectra"
    config = {
        "type": "Rescoring",
        "tag": "",
        "inputs": {
            "search_results": str(pep_out),
            "search_results_type": "MSFragger",
            "spectra": str(spec_out),
            "spectra_type": "mzml",
            "instrument_type": "QE",
        },
        "output": str(out / "output"),
        "models": {"intensity": intensity_model, "irt": irt_model},
        "prediction_server": "koina.wilhelmlab.org:443",
        "ssl": True,
        "numThreads": threads,
        "fdr_estimation_method": "percolator",
        "regressionMethod": "spline",
        "allFeatures": True,
        "massTolerance": 20,
        "unitMassTolerance": "ppm",
        # synthetic datasets: no decoy sites (FLR comes from the known truth), see Methods
        "ptm_localization": True,
        "ptm_fdr_control": False,
        "ptmLocalizationOptions": {"ptms": {"21": ["S", "T", "Y"]}, "neutral_loss": True},
    }
    path = out / "config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="ascii")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pepxml-dir", required=True, help="directory with <run>.*.pepXML files")
    parser.add_argument("--spectra-dir", required=True, help="directory with <run>/<run>.indexed.mzML")
    parser.add_argument("--runs", nargs="+", required=True, help="run ids (as used in the pepXML spectrum names)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--intensity-model", default="Prosit_2025_intensity_22PTM")
    parser.add_argument("--irt-model", default="Prosit_2025_irt_22PTM")
    args = parser.parse_args()

    out = Path(args.output_dir).resolve()
    pep_out = out / "pepxml"
    spec_out = out / "spectra"
    pep_out.mkdir(parents=True, exist_ok=True)
    spec_out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        pepxml = list(Path(args.pepxml_dir).glob(f"{run}.*.pepXML"))
        if len(pepxml) != 1:
            raise FileNotFoundError(f"expected one pepXML for run {run}, found {pepxml}")
        mzml = Path(args.spectra_dir) / run / f"{run}.indexed.mzML"
        if not mzml.exists():
            raise FileNotFoundError(mzml)
        rewrite_pepxml(pepxml[0], pep_out / f"run_{pepxml[0].name}", run)
        link(mzml, spec_out / f"run_{run}.mzML")

    print(write_config(out, args.threads, args.intensity_model, args.irt_model))


if __name__ == "__main__":
    main()
