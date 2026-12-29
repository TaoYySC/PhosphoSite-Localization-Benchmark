#!/usr/bin/env python3
"""Read original deposited spectra/search/workbook evidence into recovery_v1.

No evaluated localization score is used for truth admission. Historical inputs
and verification_v1 remain read-only. Truth recovery and FDR admission are separate.
"""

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

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from lxml import etree as E
from pipelines.run_localizers.verification_common import ROOT, BASE as OLD, DATASETS, freeze_for, read_tsv, save, js, positions

OUT = ROOT / "results/nine_method_benchmark/recovery_v1"
MAP = ROOT / "tools/synthetic_dda_mapping_validation"
sys.path.insert(0, str(ROOT / "tools/synthetic_dda_literature"))
from xlsx_stream import Workbook
from recover_truth import notation

csv.field_size_limit(64 * 1024**2)


def cv(e, name):
    x = e.find('.//{*}cvParam[@name="' + name + '"]')
    return x.get("value", "") if x is not None else ""


def sha1(path):
    h = hashlib.sha1()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


class IndexedHeaders:
    """Read exact indexed offsets; never infer native IDs from WIFF cycles."""
    def __init__(self, path):
        self.path = Path(path)
        self.f = self.path.open("rb")
        self.f.seek(-1024, 2)
        offset = int(re.search(rb'<indexListOffset>(\d+)', self.f.read())[1])
        self.f.seek(offset)
        tail = self.f.read()
        block = tail[:tail.index(b"</indexList>") + len(b"</indexList>")]
        ix = E.fromstring(block)
        spectrum_index = ix.find('index[@name="spectrum"]')
        if spectrum_index is None:
            spectrum_index = ix.find('{*}index[@name="spectrum"]')
        self.entries = [(e.get("idRef"), int(e.text)) for e in spectrum_index]
        self.by_id = dict(self.entries)

    def get(self, number=None, native_id=None):
        identity, offset = self.entries[number - 1] if native_id is None else (native_id, self.by_id[native_id])
        self.f.seek(offset)
        chunks = b""
        while b"<binaryDataArrayList" not in chunks:
            chunk = self.f.read(4096)
            if not chunk or len(chunks) > 131072:
                raise ValueError("spectrum header boundary missing")
            chunks += chunk
        chunks = chunks[chunks.index(b"<spectrum "):chunks.index(b"<binaryDataArrayList")]
        e = E.fromstring(chunks + b"</spectrum>")
        if e.get("id") != identity:
            raise ValueError("indexed native ID does not match actual header")
        return e, offset


def recover_13210():
    ds = "PXD013210"
    frozen = read_tsv(freeze_for(ds))
    run = frozen[0]["run_id"]
    original = ROOT / f"data/{ds}/raw/pride_mzml/{run}.mzML"
    recovered_source = OUT / ds / f"verified_source/{run}.mzML"
    if recovered_source.exists():
        original = recovered_source
    declared = next(r for r in read_tsv(ROOT / f"data/{ds}/metadata/repository_files.complete.tsv") if r["filename"] == original.name)
    measured = sha1(original)
    file_pass = measured == declared["checksum"] and original.stat().st_size == int(declared["file_size"])
    print("PXD013210 deposited file checksum", file_pass, flush=True)
    ix = IndexedHeaders(original)
    search_path = MAP / f"resolution_round4/originals/{ds}/xtandem/{run}.pep.xml"
    searches = {}
    for _, e in E.iterparse(str(search_path), events=("end",), tag="{*}spectrum_query"):
        searches[e.get("spectrum")] = dict(e.attrib, hits=[dict(h.attrib) for h in e.findall('.//{*}search_hit')])
        e.clear()
    # Re-read original publisher workbook, not a previously classified truth table.
    workbook = ROOT / f"data/{ds}/ground_truth/original_supplementary/pr9b00205_si_004.xlsx"
    w = Workbook(workbook)
    observations = defaultdict(list)
    alternatives = defaultdict(set)
    for sheet in w.sheets:
        it = w.rows(sheet)
        header = next(it, None)
        if not header or "answer_peptide" not in header[1]:
            continue
        for rn, values in it:
            r = dict(zip(header[1], values))
            title = str(r.get("spectrum") or "")
            m = re.fullmatch(r"(.+)\.(\d+)\.(\d+)\.(\d+)", title)
            answer = str(r.get("answer_peptide") or "")
            if not m or answer in {"", "-", "0"}:
                continue
            seq, sites, _ = notation(answer, "mass")
            pool = re.sub(r"_r\d+$", "", m[1])
            alternatives[(pool, seq, len(sites))].add(tuple(sites))
            if m[1] == run:
                r.update(source_row=rn, worksheet=sheet, title=title, sequence=seq, sites=sites, pool=pool)
                observations[(int(m[2]), int(m[4]), seq)].append(r)
    w.close()
    rows, headers, corrected = [], [], []
    for p in frozen:
        scan, z = int(p["native_scan"]), int(p["charge"])
        e, offset = ix.get(scan)
        mz, charge, rt = cv(e, "selected ion m/z"), cv(e, "charge state"), cv(e, "scan start time")
        common_fail = []
        if not file_pass:
            common_fail.append("DEPOSITED_MZML_CHECKSUM_OR_SIZE_MISMATCH")
        if e.get("index") != str(scan - 1):
            common_fail.append("CONVERTED_SCAN_INDEX_MISMATCH")
        if charge != str(z):
            common_fail.append("ORIGINAL_MZML_CHARGE_MISMATCH_OR_MISSING")
        mzppm = (float(mz) / float(p["precursor_mz"]) - 1) * 1e6
        if abs(mzppm) > 10:
            common_fail.append("FROZEN_PRECURSOR_MISMATCH")
        matches = observations.get((scan, z, p["peptide_sequence"]), [])
        source_fail, options, chains = [], set(), []
        accepted_observations = []
        for r in matches:
            fail = []
            q = searches.get(r["title"])
            if not q or p["peptide_sequence"] not in {h["peptide"] for h in q["hits"]}:
                fail.append("ORIGINAL_SEARCH_TITLE_BACKBONE_UNVERIFIED")
            if q:
                expected = float(q["precursor_neutral_mass"]) / z + 1.00727646677
                if abs((float(mz) / expected - 1) * 1e6) > 10:
                    fail.append("ORIGINAL_QUERY_PRECURSOR_MISMATCH")
                if abs(float(rt) * 60 - float(q["retention_time_sec"])) > .1:
                    fail.append("ORIGINAL_QUERY_RETENTION_TIME_MISMATCH")
            predseq, predsites, predmods = notation(str(r.get("peptide") or ""), "mass")
            # Identity/chemical phosphate count is distinct from predicted position.
            if predseq != p["peptide_sequence"] or len(predsites) != 1:
                fail.append("SOURCE_BACKBONE_OR_PHOSPHATE_COUNT_MISMATCH")
            if str(r.get("precursor_match")) != "1" or str(r.get("peptide_sequence_exists")) != "1" or str(r.get("carryover_potential")) == "1":
                fail.append("SOURCE_IDENTITY_OR_CARRYOVER_FLAG")
            ox, unknown = [], []
            for modification in predmods:
                pos, delta = modification.split(":", 1)
                residue = predseq[int(pos) - 1]
                if residue == "M" and abs(float(delta) - 147.04) < .05:
                    ox.append(int(pos))
                elif not (residue == "C" and abs(float(delta) - 160.03) < .05):
                    unknown.append(modification)
            if tuple(sorted(ox)) != positions(p.get("oxidation_sites")) or unknown:
                fail.append("NONPHOSPHO_CHEMISTRY_MISMATCH")
            opts = alternatives[(r["pool"], p["peptide_sequence"], 1)]
            options.update(opts)
            if len(opts) != 1:
                fail.append("INDEPENDENT_POOL_POSITIONAL_ISOMERS")
            chains.append(f"{workbook}!{r['worksheet']}:row={r['source_row']}|{search_path}:{r['title']}|mzML_offset={offset}")
            if not fail:
                accepted_observations.append(r)
            source_fail.extend(fail)
        reasons = list(common_fail)
        if not matches:
            reasons.append("NO_ORIGINAL_WORKBOOK_SCAN_CHARGE_BACKBONE_MATCH")
        elif not accepted_observations:
            reasons.extend(source_fail)
        if len(options) != 1:
            reasons.append("NO_UNIQUE_INDEPENDENT_POOL_TRUTH")
        if any(len(s) != 1 or not set(s) <= set(positions(p["candidate_sites"])) for s in options):
            reasons.append("TRUTH_OUTSIDE_CANONICAL_CANDIDATES")
        rows.append(dict(dataset=ds, psm_id=p["psm_id"], truth_status="VERIFIED" if not reasons else "PENDING",
            true_phospho_sites=";".join(map(str, next(iter(options)))) if len(options) == 1 else "",
            independent_true_site_alternatives="|".join(";".join(map(str, s)) for s in sorted(options)),
            all_reasons=";".join(sorted(set(reasons))), source_path=str(workbook), source_provenance="\n".join(chains),
            raw_file=p["raw_file"], native_scan=scan, charge=z, peptide_sequence=p["peptide_sequence"],
            native_spectrum_id=e.get("id"), measured_rt_min=rt, measured_mz=mz,
            admission_basis="published independent pool answer + exact original query + checksum-verified deposited mzML; no site prediction agreement"))
        headers.append(dict(dataset=ds, psm_id=p["psm_id"], path=str(original), byte_offset=offset,
            native_id=e.get("id"), index=e.get("index"), source_charge=charge, source_mz=mz,
            source_rt_min=rt, frozen_rt_min=p["retention_time_min"], frozen_mz_delta_ppm=mzppm,
            header_xml=E.tostring(e).decode()))
        corrected.append(dict(p, retention_time_min=rt, precursor_mz=mz))
    ix.f.close()
    save(OUT / ds / "truth_recovered.tsv", rows)
    save(OUT / ds / "original_spectrum_headers.tsv", headers)
    save(OUT / ds / "proposed_input_v2.tsv", corrected)
    js(OUT / ds / "source_integrity.json", dict(path=str(original), sha1=measured,
        repository_record=declared, checksum_and_size_pass=file_pass,
        malformed_WIFF_checksum_is_not_repaired=True, deposited_mzML_is_direct_evidence=True,
        original_search=str(search_path), original_queries=len(searches), original_workbook=str(workbook),
        truth_counts=dict(Counter(r["truth_status"] for r in rows)),
        proposed_input_activated=False, historical_inputs_modified=False,
        retention_time_changes=sum(abs(float(h["source_rt_min"]) - float(h["frozen_rt_min"])) > .001 for h in headers)))
    print(ds, Counter(r["truth_status"] for r in rows), Counter(r["all_reasons"] for r in rows), flush=True)


def recover_31171():
    ds = "PXD031171"
    old = {r["psm_id"]: r for r in read_tsv(OLD / "stage01/truth_mapping_audit.tsv") if r["dataset"] == ds}
    native_path = MAP / "resolution_round4/native_thermo_headers.tsv"
    native = {(Path(r["raw_path"]).name, r["scan_number"]): r for r in read_tsv(native_path)}
    integrity = {r["raw_file"]: r for r in read_tsv(MAP / "resolution_round4/PXD031171_RAW_integrity.tsv")}
    source_items = {}
    for run in {r["run_id"] for r in read_tsv(freeze_for(ds))}:
        path = ROOT / f"data/{ds}/data/{ds}/{run}.mzIdentML"
        for _, e in E.iterparse(str(path), events=("end",), tag="{*}SpectrumIdentificationResult"):
            scan = re.search(r"\bscan=(\d+)", e.get("spectrumID", ""))
            if scan:
                for item in e.findall("{*}SpectrumIdentificationItem"):
                    source_items[(run + ".raw", scan[1], item.get("id"))] = dict(item.attrib, spectrumID=e.get("spectrumID"), source_path=str(path))
            e.clear()
    rows, mass_audit = [], []
    for p in read_tsv(freeze_for(ds)):
        r = dict(old[p["psm_id"]])
        n = native.get((p["raw_file"], p["native_scan"]))
        sii = p["psm_id"].split("published_sii=")[-1]
        q = source_items.get((p["raw_file"], p["native_scan"], sii))
        reasons = []
        fields = []
        if not n or n["status"] != "NATIVE_RAW_API_READ" or n["ms_order"] != "Ms2":
            reasons.append("NATIVE_MS2_HEADER_UNVERIFIED")
        if integrity.get(p["raw_file"], {}).get("sha1_matches") != "True":
            reasons.append("RAW_REPOSITORY_SHA1_UNVERIFIED")
        if not q or q.get("passThreshold") != "true" or q.get("chargeState") != p["charge"] or abs(float(q.get("experimentalMassToCharge", 0)) - float(p["precursor_mz"])) > 1e-6:
            reasons.append("ORIGINAL_MZIDENTML_PSM_IDENTITY_MISMATCH")
        if n:
            if n["trailer_charge"] != p["charge"]:
                reasons.append("NATIVE_CHARGE_DISAGREEMENT")
            if abs(float(n["retention_time_minutes"]) - float(p["retention_time_min"])) > .02:
                reasons.append("SOURCE_NATIVE_RT_DISAGREEMENT")
            for field in ("precursor_mz", "monoisotopic_mz"):
                if n[field] not in {"", "NR", "0", "0.0000"}:
                    ppm = (float(n[field]) / float(p["precursor_mz"]) - 1) * 1e6
                    fields.append((field, ppm, n[field]))
            if not fields or min(abs(f[1]) for f in fields) > 10:
                reasons.append("NO_RECORDED_NATIVE_PRECURSOR_WITHIN10PPM")
        prior_reasons = [v for v in r["all_reasons"].split(";") if v and v != "FROZEN_TO_EXPERIMENTAL_MGF_IDENTITY_CONFLICT"]
        reasons.extend(prior_reasons)
        r.update(truth_status="VERIFIED" if not reasons else "PENDING", all_reasons=";".join(sorted(set(reasons))),
            primary_reason=sorted(set(reasons))[0] if reasons else "", native_source_path=str(native_path),
            original_psm_source=q["source_path"] if q else "", native_precursor_observations=json.dumps(fields),
            admission_basis="exact original SII/scan/charge/RT + independent design + recorded native isolation or monoisotopic precursor; no guessed isotope correction")
        rows.append(r)
        mass_audit.append(dict(dataset=ds, psm_id=p["psm_id"], previous_status=old[p["psm_id"]]["truth_status"],
            current_status=r["truth_status"], frozen_mz=p["precursor_mz"], native_fields=json.dumps(fields), reasons=r["all_reasons"]))
    save(OUT / ds / "truth_recovered.tsv", rows)
    save(OUT / ds / "precursor_semantics_audit.tsv", mass_audit)
    print(ds, Counter(r["truth_status"] for r in rows), flush=True)


def prepare_759():
    ds = "PXD000759"
    frozen = read_tsv(freeze_for(ds))
    wanted = {(r["raw_file"], r["native_scan"], r["charge"], r["peptide_sequence"]): r for r in frozen}
    audit = ROOT / f"data/{ds}/ground_truth/repository_audit"
    evidence = {(r["raw_filename"], r["sequence"]): r for r in read_tsv(audit / "PXD000759_true_site_evidence.tsv")}
    selected = []
    # Stream all original PIN-linked identifications; never require pyAscore output
    # or predicted phosphosite agreement.
    with (audit / "PXD000759_recovered_identifications.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = (r["raw_filename"], r["scan"], r["charge"], r["sequence"])
            if k not in wanted or r["target_decoy"] != "1" or not r["mokapot_q_value"] or not 0 <= float(r["mokapot_q_value"]) < .01 or r["phosphorylation_count"] != "1":
                continue
            ref = evidence.get((r["raw_filename"], r["sequence"]))
            if not ref or ref["library_member_parent"] not in r["proteins"].split(";"):
                continue
            mods = json.loads(r["modification_positions_and_masses_json"])
            ox = tuple(sorted(int(m["position_1based"]) for m in mods if abs(float(m["mass_delta"]) - 15.9949) < .01))
            p = wanted[k]
            if ox != positions(p.get("oxidation_sites")):
                continue
            selected.append(dict(dataset=ds, psm_id=p["psm_id"], raw_file=p["raw_file"], native_scan=p["native_scan"], charge=p["charge"],
                peptide_sequence=p["peptide_sequence"], true_phospho_sites=ref["independent_design_site_1based"],
                original_pin=str(audit / r["source_file"]), original_pin_row=r["source_row"], original_spec_id=r["spectrum_identifier"],
                q_value=r["mokapot_q_value"], independent_design=ref["independent_source"],
                parent=ref["library_member_parent"], full_modifications=r["modification_positions_and_masses_json"],
                fixed_search_modifications=r["fixed_search_modifications_json"],
                raw_path=str(ROOT / f"data/{ds}/raw/direct/{p['raw_file']}")))
    save(OUT / ds / "independent_design_identification_links.tsv", selected)
    requests = [dict(raw_path=r["raw_path"], scan=r["native_scan"]) for r in selected]
    save(OUT / ds / "native_requests.tsv", requests, columns=["raw_path", "scan"])
    print(ds, "independent high-confidence exact links", len(selected), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    recover_13210()
    recover_31171()
    prepare_759()
