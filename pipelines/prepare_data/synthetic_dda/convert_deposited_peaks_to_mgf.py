#!/usr/bin/env python3
"""Convert deposited PEAK mzML/mzXML into formal spectra MGF (+ copy mzML).

Used when ThermoRawFileParser cannot run (TripleTOF mzXML / deposited mzML).
Writes results/<PXD>/formal/spectra/<run_id>/<run_id>.{mgf,mzML,metadata}.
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
import shutil
from pathlib import Path

import numpy as np
from pyteomics import mzml, mzxml

ROOT = DATA


def _as_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if not value:
            return default
        value = value[0]
    if isinstance(value, dict):
        for key in ("precursorMz", "value", "m/z", "selected ion m/z"):
            if key in value:
                return _as_float(value[key], default)
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _iter_ms2(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".mzml":
        reader = mzml.read(str(path))
    elif suffix == ".mzxml":
        reader = mzxml.read(str(path))
    else:
        raise ValueError(f"unsupported peak format: {path}")
    with reader as handle:
        # Decode errors raise inside next(), so they must be caught around next().
        while True:
            try:
                spectrum = next(handle)
            except StopIteration:
                break
            except Exception:
                # Skip spectra with undecodable binary payloads.
                continue
            try:
                ms_level = spectrum.get("ms level") or spectrum.get("msLevel")
                if int(ms_level or 0) != 2:
                    continue
                yield spectrum
            except Exception:
                continue


def _scan_id(spectrum: dict) -> int:
    """Return the scan number expected by pepXML / freeze native_scan.

    Thermo mzML uses scan=N. TripleTOF / WIFF deposits often keep native
    cycle/experiment ids; TPP pepXML start_scan matches 1-based spectrum
    index (index + 1) on those files, not cycle.
    """
    for key in ("num", "scanNum", "id", "spectrum title", "index"):
        value = spectrum.get(key)
        if value is None:
            continue
        text = str(value)
        if "scan=" in text:
            return int(text.split("scan=")[-1].split()[0].split('"')[0])
        # Prefer index+1 for WIFF nativeID mzML (cycle=/experiment=).
        if "cycle=" in text or "experiment=" in text:
            if spectrum.get("index") is not None:
                return int(spectrum["index"]) + 1
        if key == "index":
            return int(value) + 1
        digits = "".join(ch for ch in text if ch.isdigit())
        if digits and key not in {"id", "spectrum title"}:
            return int(digits)
    if spectrum.get("index") is not None:
        return int(spectrum["index"]) + 1
    raise ValueError(f"cannot parse scan id from {list(spectrum.keys())}")


def _precursor(spectrum: dict) -> tuple[float, int]:
    if "precursorMz" in spectrum:
        precursor = spectrum["precursorMz"]
        if isinstance(precursor, list):
            if len(precursor) != 1:
                raise ValueError("ambiguous mzXML precursor list")
            precursor = precursor[0]
        mz = _as_float(precursor)
        # pyteomics retains mzXML precursor attributes on the nested precursor,
        # not on the enclosing scan. Never substitute a guessed charge.
        nested_charge = precursor.get("precursorCharge") if isinstance(precursor, dict) else None
        charge = int(_as_float(nested_charge or spectrum.get("precursorCharge") or spectrum.get("charge") or 0))
        return mz, charge
    precursor_list = spectrum.get("precursorList", {}).get("precursor")
    if isinstance(precursor_list, list) and precursor_list:
        selected = precursor_list[0].get("selectedIonList", {}).get("selectedIon", [{}])[0]
        mz = _as_float(selected.get("selected ion m/z") or selected.get("m/z"))
        charge = int(_as_float(selected.get("charge state") or selected.get("charge")))
        return mz, charge
    return 0.0, 0


def _retention_seconds(spectrum: dict):
    value = spectrum.get("retentionTime")
    if value is None:
        scans = spectrum.get("scanList", {}).get("scan", [])
        value = scans[0].get("scan start time") if scans else None
    if value is None:
        return None
    # pyteomics unitfloat carries the source unit for both mzXML and mzML.
    unit = str(getattr(value, "unit_info", "")).lower()
    if "minute" in unit:
        return float(value) * 60
    if "second" in unit:
        return float(value)
    raise ValueError(f"retention time has no recognized unit: {unit!r}")


def _write_mgf(path: Path, entries: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            params = entry["params"]
            handle.write("BEGIN IONS\n")
            handle.write(f"TITLE={params['title']}\n")
            handle.write(f"SCANS={params['scans']}\n")
            mz, charge = params["pepmass"][0], (params["pepmass"][1] if len(params["pepmass"]) > 1 else 0)
            if charge:
                handle.write(f"PEPMASS={mz}\n")
                handle.write(f"CHARGE={charge}+\n")
            else:
                handle.write(f"PEPMASS={mz}\n")
            if params.get("rtinseconds") is not None:
                handle.write(f"RTINSECONDS={params['rtinseconds']}\n")
            mz_array = entry["m/z array"]
            intensity = entry["intensity array"]
            for mzi, inten in zip(mz_array, intensity):
                handle.write(f"{float(mzi):.6f} {float(inten):.6f}\n")
            handle.write("END IONS\n")


def convert(run_id: str, source: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    mgf_path = output_dir / f"{run_id}.mgf"
    mzml_path = output_dir / f"{run_id}.mzML"
    if source.suffix.lower() == ".mzml" and source.resolve() != mzml_path.resolve():
        if not mzml_path.exists():
            shutil.copy2(source, mzml_path)
    spectra = []
    skipped = 0
    for spectrum in _iter_ms2(source):
        try:
            scan = _scan_id(spectrum)
            mz, charge = _precursor(spectrum)
            mz_raw = spectrum.get("m/z array")
            intensity_raw = spectrum.get("intensity array")
            if mz_raw is None or intensity_raw is None:
                skipped += 1
                continue
            mz_array = np.asarray(mz_raw, dtype=float)
            intensity = np.asarray(intensity_raw, dtype=float)
            if mz_array.size == 0:
                skipped += 1
                continue
            params = {
                "title": f"{run_id}.{scan}.{scan}.{charge or 0}",
                "scans": str(scan),
                "pepmass": (mz, charge) if charge > 0 else (mz,),
                "rtinseconds": _retention_seconds(spectrum),
            }
            spectra.append({"m/z array": mz_array, "intensity array": intensity, "params": params})
        except Exception:
            skipped += 1
            continue
    _write_mgf(mgf_path, spectra)
    meta = output_dir / f"{run_id}-metadata.txt"
    meta.write_text(
        f"source={source}\nms2_count={len(spectra)}\nskipped={skipped}\n",
        encoding="utf-8",
    )
    return {
        "run_id": run_id,
        "mgf": str(mgf_path),
        "ms2_count": len(spectra),
        "skipped": skipped,
        "mzml": str(mzml_path) if mzml_path.exists() else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, help="Isolated output directory for a new conversion revision")
    args = parser.parse_args()
    source = args.source if args.source.is_absolute() else args.root / args.source
    if not source.is_file():
        raise SystemExit(f"missing source: {source}")
    output = args.output_dir or args.root / "results" / args.dataset / "formal" / "spectra" / args.run_id
    info = convert(args.run_id, source, output)
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
