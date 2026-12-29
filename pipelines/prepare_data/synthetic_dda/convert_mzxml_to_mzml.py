#!/usr/bin/env python3
"""Convert deposited mzXML → mzML (+ symlink indexed.mzML) for AScorePro/PTMProphet.

Preserves scan numbers from mzXML num= so freeze native_scan keeps matching.
PRIDE PXD004573 only deposits mzXML (no mzML/RAW).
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
from pathlib import Path

import numpy as np
from psims.mzml.writer import MzMLWriter
from pyteomics import mzxml

ROOT = DATA


def _precursor(spectrum: dict) -> tuple[float, int]:
    pmz = spectrum.get("precursorMz")
    if isinstance(pmz, list):
        pmz = pmz[0] if pmz else {}
    if isinstance(pmz, dict):
        mz = float(pmz.get("precursorMz") or pmz.get("value") or 0.0)
        charge = int(float(pmz.get("precursorCharge") or 0) or 0)
        return mz, charge
    if pmz is not None:
        return float(pmz), int(float(spectrum.get("precursorCharge") or 0) or 0)
    return 0.0, 0


def _iter_spectra(source: Path):
    with mzxml.read(str(source)) as reader:
        for spectrum in reader:
            try:
                ms_level = int(spectrum.get("msLevel") or spectrum.get("ms level") or 0)
                scan = int(float(spectrum.get("num") or spectrum.get("scanNum") or 0))
                mz = spectrum.get("m/z array")
                intensity = spectrum.get("intensity array")
                if scan <= 0 or mz is None or intensity is None:
                    continue
                mz_arr = np.asarray(mz, dtype=float)
                inten_arr = np.asarray(intensity, dtype=float)
                if mz_arr.size == 0:
                    continue
                yield {
                    "ms_level": ms_level,
                    "scan": scan,
                    "mz": mz_arr,
                    "intensity": inten_arr,
                    "rt": float(spectrum.get("retentionTime") or 0.0),
                    "precursor": _precursor(spectrum) if ms_level >= 2 else (0.0, 0),
                }
            except Exception:
                continue


def convert(source: Path, mzml_path: Path, indexed_path: Path | None = None) -> dict:
    mzml_path.parent.mkdir(parents=True, exist_ok=True)
    # Pass 1: count only (drop arrays immediately).
    count = n_ms1 = n_ms2 = 0
    for item in _iter_spectra(source):
        count += 1
        if item["ms_level"] >= 2:
            n_ms2 += 1
        else:
            n_ms1 += 1
    # Pass 2: stream-write.
    with MzMLWriter(str(mzml_path), close=True) as writer:
        writer.controlled_vocabularies()
        writer.file_description(["MS1 spectrum", "MSn spectrum", "centroid spectrum"])
        writer.software_list([{"id": "psims", "version": "1.0", "params": ["python"]}])
        writer.instrument_configuration_list(
            [
                writer.InstrumentConfiguration(
                    "IC1",
                    [
                        writer.Source(1, ["electrospray ionization"]),
                        writer.Analyzer(2, ["quadrupole"]),
                        writer.Detector(3, ["electron multiplier"]),
                    ],
                )
            ]
        )
        methods = [
            writer.ProcessingMethod(
                order=1, software_reference="psims", params=["Conversion to mzML"]
            )
        ]
        writer.data_processing_list([writer.DataProcessing(methods, id="DP1")])
        with writer.run(id="run_1", instrument_configuration="IC1"):
            with writer.spectrum_list(count=count):
                for item in _iter_spectra(source):
                    precursor_information = None
                    if item["ms_level"] >= 2:
                        precursor_mz, charge = item["precursor"]
                        precursor_information = {
                            "mz": precursor_mz,
                            "intensity": 0.0,
                            "charge": charge if charge else None,
                            "activation": ["collision-induced dissociation"],
                        }
                    writer.write_spectrum(
                        item["mz"],
                        item["intensity"],
                        id=f"scan={item['scan']}",
                        params=[
                            f"MS{item['ms_level']} spectrum",
                            {"ms level": item["ms_level"]},
                        ],
                        scan_start_time=item["rt"] if item["rt"] else None,
                        precursor_information=precursor_information,
                        centroided=True,
                    )
    if indexed_path is not None:
        if indexed_path.exists() or indexed_path.is_symlink():
            indexed_path.unlink()
        indexed_path.symlink_to(mzml_path.name)
    return {
        "mzml": str(mzml_path),
        "ms1": n_ms1,
        "ms2": n_ms2,
        "written": count,
        "skipped": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    source = args.source if args.source.is_absolute() else args.root / args.source
    if not source.is_file():
        raise SystemExit(f"missing source: {source}")
    out = args.root / "results" / args.dataset / "formal" / "spectra" / args.run_id
    info = convert(source, out / f"{args.run_id}.mzML", out / f"{args.run_id}.indexed.mzML")
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
