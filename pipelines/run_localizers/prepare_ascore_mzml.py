#!/usr/bin/env python3
"""Build scan-subset uncompressed 64-bit mzML for AScorePro from package mzML.

Only spectra referenced by native/ascorepro/<run>/peptides.tsv are rewritten,
which keeps conversion tractable for large zlib mzML files.
"""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from lxml import etree

from psims.mzml.writer import MzMLWriter
from pyteomics import mzml as py_mzml


def _parse_scan(spec) -> int | None:
    scan_id = str(spec.get("id", ""))
    if "scan=" in scan_id:
        try:
            return int(scan_id.split("scan=")[-1].split()[0].split(";")[0])
        except ValueError:
            pass
    idx = spec.get("index")
    return int(idx) + 1 if idx is not None else None


def _rt(spec):
    for scan_list in spec.get("scanList", {}).get("scan", []) or []:
        rt = scan_list.get("scan start time")
        if rt is not None:
            return float(rt)
    return None


def _precursor(spec):
    for prec in spec.get("precursorList", {}).get("precursor", []) or []:
        sel = (prec.get("selectedIonList") or {}).get("selectedIon") or []
        if not sel:
            continue
        ion = sel[0]
        charge = ion.get("charge state")
        return float(ion.get("selected ion m/z") or 0.0), (int(charge) if charge else None)
    return 0.0, None


def needed_scans(peptides: Path) -> set[int]:
    with peptides.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        return set()
    key = "scan" if "scan" in rows[0] else ("native_scan" if "native_scan" in rows[0] else None)
    if key is None:
        raise ValueError(f"peptides.tsv lacks scan column: {peptides}")
    return {int(r[key]) for r in rows if r.get(key)}


def _spec_record(spec, scan: int) -> dict | None:
    mz = spec.get("m/z array")
    intensity = spec.get("intensity array")
    if mz is None or intensity is None:
        return None
    windows = []
    for entry in spec.get("scanList", {}).get("scan", []):
        for window in entry.get("scanWindowList", {}).get("scanWindow", []):
            lower = window.get("scan window lower limit")
            upper = window.get("scan window upper limit")
            if lower is not None and upper is not None and float(upper) > float(lower):
                windows.append((float(lower), float(upper)))
    # The native reader defaults both boundaries to zero when these CV terms
    # are absent, silently producing no theoretical ions. Keep source windows;
    # explicitly mark an observed-span fallback when a deposited source omits them.
    window_source = "source_acquisition_window"
    if not windows and len(mz):
        windows = [(float(min(mz)), float(max(mz)))]
        window_source = "observed_peak_span_source_window_unavailable"
    return {
        "id": f"scan={scan}",
        "ms_level": int(spec.get("ms level", 0) or 0),
        "mz": mz,
        "intensity": intensity,
        "rt": _rt(spec),
        "precursor": _precursor(spec),
        "scan_windows": windows,
        "scan_window_source": window_source,
    }


def _lookup_keys_for_id_style(sample_id: str, scan: int) -> list[str]:
    """Best-first get_by_id keys (wrong keys first are very expensive)."""
    sid = str(sample_id or "")
    if "controllerType=" in sid and "scan=" in sid:
        return [f"controllerType=0 controllerNumber=1 scan={scan}"]
    if "scan=" in sid:
        return [f"scan={scan}"]
    return []


def _fetch_indexed(index_path: Path, wanted: set[int]) -> dict[int, dict]:
    found: dict[int, dict] = {}
    with py_mzml.MzML(str(index_path), use_index=True, read_schema=False) as reader, index_path.open("rb") as binary:
        keys = list(reader.default_index)
        n_spec = len(keys)
        sample_id = keys[0] if keys else ""
        use_index_pos = "scan=" not in sample_id
        offsets = reader.default_index
        for scan in sorted(wanted):
            key = None
            if use_index_pos:
                if 1 <= scan <= n_spec:
                    key = keys[scan - 1]
            else:
                for candidate in _lookup_keys_for_id_style(sample_id, scan):
                    if candidate in offsets:
                        key = candidate
                        break
            if key is None:
                continue
            # pyteomics iterparse on a rootless fragment can read ahead into
            # another spectrum and raise XMLSyntaxError, silently triggering a
            # full-file rescan for every requested ID. Parse one bounded XML
            # element at the indexed byte offset instead.
            binary.seek(offsets[key])
            fragment = bytearray()
            closing = b"</spectrum>"
            while closing not in fragment:
                block = binary.read(65536)
                if not block or len(fragment) > 128 * 1024 * 1024:
                    raise ValueError(f"Invalid indexed spectrum fragment: {key}")
                fragment.extend(block)
            fragment = bytes(fragment).split(closing, 1)[0] + closing
            wrapper = (b'<mzML xmlns="http://psi.hupo.org/ms/mzml" '
                       b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">' + fragment + b'</mzML>')
            element = etree.fromstring(wrapper, parser=etree.XMLParser(huge_tree=True))[0]
            if element.get("id") != key:
                raise ValueError(f"Indexed offset/ID mismatch: {key}")
            spec = reader._get_info_smart(element)
            if _parse_scan(spec) != scan:
                raise ValueError(f"Indexed spectrum scan mismatch: {key} vs {scan}")
            rec = _spec_record(spec, scan)
            if rec is not None:
                found[scan] = rec
    return found


def _fetch_sequential(source: Path, wanted: set[int]) -> dict[int, dict]:
    found: dict[int, dict] = {}
    with py_mzml.MzML(str(source)) as reader:
        for spec in reader:
            scan = _parse_scan(spec)
            if scan is None or scan not in wanted or scan in found:
                continue
            rec = _spec_record(spec, scan)
            if rec is None:
                continue
            found[scan] = rec
            if len(found) == len(wanted):
                break
    return found


def convert_subset(source: Path, target: Path, scans: set[int], indexed: Path | None = None,
                   precursor_charges: dict[int, int] | None = None) -> dict:
    if not scans:
        raise ValueError(f"no scans requested for {source}")
    wanted = set(scans)
    index_path = indexed if indexed and indexed.is_file() else source
    # Always prefer indexed random access (correct Thermo native id / WIFF
    # index+1). Sequential zlib fallback only when indexed misses scans —
    # forced sequential on dense Thermo thrash the disk under workers>1.
    try:
        found = _fetch_indexed(index_path, wanted)
        if len(found) != len(wanted):
            found = _fetch_sequential(source, wanted)
    except Exception:
        found = _fetch_sequential(source, wanted)
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f"{source}: missing {len(missing)} scans; first={missing[:10]}")

    restored_charges=[]
    for scan,record in found.items():
        mz,charge=record['precursor']
        if record['ms_level']>=2 and (charge is None or charge<=0):
            source_charge=(precursor_charges or {}).get(scan)
            if source_charge is None:
                raise ValueError(f'{source}: scan {scan} has no precursor charge; explicit PSM evidence required')
            record['precursor']=(mz,source_charge)
            restored_charges.append(dict(scan=scan,charge=source_charge,evidence='exact_run_scan_psm_manifest'))

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.mzML")
    partial.unlink(missing_ok=True)
    ordered = [found[s] for s in sorted(found)]
    with MzMLWriter(str(partial), close=True) as writer:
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
                order=1,
                software_reference="psims",
                params=["AScorePro scan-subset uncompressed mzML"],
            )
        ]
        writer.data_processing_list([writer.DataProcessing(methods, id="DP1")])
        with writer.run(id="run_1", instrument_configuration="IC1"):
            with writer.spectrum_list(count=len(ordered)):
                for item in ordered:
                    precursor_information = None
                    if item["ms_level"] >= 2:
                        precursor_mz, charge = item["precursor"]
                        precursor_information = {
                            "mz": precursor_mz,
                            "intensity": 0.0,
                            "charge": charge,
                            "activation": ["collision-induced dissociation"],
                        }
                    writer.write_spectrum(
                        item["mz"],
                        item["intensity"],
                        id=item["id"],
                        params=[
                            f"MS{item['ms_level']} spectrum",
                            {"ms level": item["ms_level"]},
                        ],
                        scan_start_time=item["rt"],
                        scan_window_list=item["scan_windows"],
                        precursor_information=precursor_information,
                        centroided=True,
                        compression="none",
                        encoding={"m/z array": float, "intensity array": float},
                    )
    partial.replace(target)
    return {
        "source": str(source),
        "target": str(target),
        "requested_scans": len(scans),
        "written_scans": len(ordered),
        "scan_window_sources": dict(__import__("collections").Counter(r["scan_window_source"] for r in ordered)),
        "restored_precursor_charges": restored_charges,
    }


def convert_one(
    row: dict,
    package: Path,
    output_dir: Path,
    stage_tmpdir: Path | None = None,
    stage_semaphore=None,
) -> dict:
    import shutil

    run_id = row["run_id"]
    source = Path(row["mzml_path"])
    indexed = Path(row["indexed_mzml_path"]) if row.get("indexed_mzml_path") else None
    peptides = package / "native" / "ascorepro" / run_id / "peptides.tsv"
    if not source.is_file():
        raise FileNotFoundError(f"missing mzML for {run_id}: {source}")
    if not peptides.is_file():
        raise FileNotFoundError(f"missing peptides for {run_id}: {peptides}")
    target = output_dir / run_id / f"{run_id}.ascorepro.mzML"
    marker = output_dir / run_id / "ascorepro.mzML.complete.json"
    scans = needed_scans(peptides)
    precursor_charges={}
    manifest=peptides.parent/'psm_manifest.tsv'
    if not manifest.exists():manifest=package/'common/psm_manifest.tsv'
    if manifest.exists():
        with manifest.open() as handle:
            for psm in csv.DictReader(handle,delimiter='\t'):
                if psm.get('run_id',run_id)!=run_id:continue
                scan=int(psm['native_scan']);charge=int(psm['charge'])
                if scan in precursor_charges and precursor_charges[scan]!=charge:
                    raise ValueError(f'{run_id} scan {scan}: conflicting precursor charges require separate views')
                precursor_charges[scan]=charge
    charge_contract=__import__('hashlib').sha256(json.dumps(precursor_charges,sort_keys=True).encode()).hexdigest()
    if (
        target.is_file()
        and marker.is_file()
        and target.stat().st_size > 0
        and json.loads(marker.read_text()).get("requested_scans") == len(scans)
        and json.loads(marker.read_text()).get("scan_window_sources")
        and json.loads(marker.read_text()).get('precursor_charge_contract_sha256')==charge_contract
    ):
        return {"run_id": run_id, "status": "skipped", "target": str(target)}

    staged_dir = None
    read_source = source
    read_indexed = indexed
    try:
        # Stage large zlib mzML onto a faster local disk (e.g. /tmp on SSD/system disk)
        # so concurrent random reads do not thrash the shared HDD.
        if stage_tmpdir is not None:
            staged_dir = Path(stage_tmpdir) / run_id
            staged_dir.mkdir(parents=True, exist_ok=True)
            # One indexed mzML contains all spectra: do not copy both versions.
            stage_source = indexed if indexed is not None and indexed.is_file() else source
            staged_source = staged_dir / stage_source.name
            with stage_semaphore if stage_semaphore is not None else nullcontext():
                if not staged_source.is_file() or staged_source.stat().st_size != stage_source.stat().st_size:
                    temporary = staged_source.with_suffix(staged_source.suffix + ".copying")
                    shutil.copy2(stage_source, temporary)
                    temporary.replace(staged_source)
            read_source = staged_source
            read_indexed = staged_source
        info = convert_subset(read_source, target, scans, indexed=read_indexed,precursor_charges=precursor_charges)
        info['precursor_charge_contract_sha256']=charge_contract
    finally:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)

    if stage_tmpdir is not None:
        info["staged_from"] = str(source)
    marker.write_text(json.dumps({"status": "complete", **info}, indent=2) + "\n")
    return {"run_id": run_id, "status": "converted", **info}


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage-workers", type=int, default=1,
                        help="Limit simultaneous source copies from shared storage (default: 1)")
    parser.add_argument(
        "--stage-tmpdir",
        type=Path,
        default=None,
        help="Copy source mzML to this fast local dir before convert (reduces HDD thrashing).",
    )
    args = parser.parse_args()

    assets = list(csv.DictReader((args.package / "common/run_assets.tsv").open(), delimiter="\t"))
    if args.run_id:
        wanted = set(args.run_id)
        assets = [r for r in assets if r["run_id"] in wanted]
    # Smallest scan sets first so progress is visible and short runs finish early.
    def _scan_count(row: dict) -> int:
        pep = args.package / "native" / "ascorepro" / row["run_id"] / "peptides.tsv"
        try:
            return len(needed_scans(pep))
        except Exception:
            return 10**9

    assets = sorted(assets, key=_scan_count)

    results = []
    workers = max(1, args.workers)
    from threading import BoundedSemaphore
    stage_semaphore = BoundedSemaphore(max(1, args.stage_workers))
    if args.stage_tmpdir is not None:
        args.stage_tmpdir.mkdir(parents=True, exist_ok=True)

    def _run(row: dict) -> dict:
        try:
            return convert_one(
                row, args.package, args.output_dir, stage_tmpdir=args.stage_tmpdir,
                stage_semaphore=stage_semaphore
            )
        except Exception as exc:  # noqa: BLE001 — keep other runs going
            return {"run_id": row["run_id"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}

    if workers == 1 or len(assets) <= 1:
        for row in assets:
            item = _run(row)
            results.append(item)
            print(json.dumps(item), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run, row): row["run_id"] for row in assets}
            for fut in as_completed(futs):
                item = fut.result()
                results.append(item)
                print(json.dumps(item), flush=True)
    n_err = sum(1 for r in results if r.get("status") == "error")
    print(json.dumps({"converted": len(results), "errors": n_err, "runs": [r["run_id"] for r in results]}))
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
