#!/usr/bin/env python3
"""Rerun native joint peak alignment with fixed oxidation positions.

import os
Only candidate eligibility is corrected; library, weights, alignment, scoring,
and native CSV precision remain unchanged. Writes an isolated revision.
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
import subprocess
from pathlib import Path
from datetime import datetime, timezone

from pipelines.run_localizers.audit_campaign import ROOT, read_tsv

BASE = ROOT / "results/nine_method_benchmark/verification_v1"
NATIVE = ROOT / "results/three_methods_reproduction/DeepMS2-phospho"
AUDIT = ROOT / "results/nine_method_benchmark/evaluation_v1/deepms2_audit"
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")


def corrected_script(text):
    needle = "  actualMZ = spectra[[spectrumIndex]]$pepMass[1]"
    guard = '''  # Benchmark fix: only phosphorylation positions may vary.
  # Removing phosphate markers preserves every oxidation position.
  fixedQuery = gsub('\\\\*', '', psm$peptide[i])
  referenceIndexes = referenceIndexes[
    gsub('\\\\*', '', modifiedSequence[referenceIndexes]) == fixedQuery
  ]
  if (length(referenceIndexes) == 0) stop('No fixed-modification reference')

'''
    if text.count(needle) != 1:
        raise ValueError("Unexpected native matcher version")
    return text.replace(needle, guard + needle)


def main():
    stage = BASE / "stage02"
    stage.mkdir(parents=True, exist_ok=True)
    native_script = ROOT / "tools/DeepMS2-phospho/code/scripts/spectral_matching.R"
    corrected = corrected_script(native_script.read_text())
    matcher = stage / "spectral_matching_fixed_modifications.R"
    matcher.write_text(corrected)
    affected = read_tsv(AUDIT / "oxidation_candidate_mismatches.tsv")
    by_ds = {}
    for row in affected:
        by_ds.setdefault(row["dataset"], set()).add(row["psm_id"])
    jobs = []
    for ds, wanted in by_ds.items():
        for variant in (["full", "supplement"] if ds == "PXD000138" else ["full"]):
            source = NATIVE / ds / variant
            mapping = [r for r in read_tsv(source / "psm_map.tsv") if r["psm_id"] in wanted]
            if not mapping:
                continue
            titles = {r["spectrum"] for r in mapping}
            psm_path = next(source.glob("*.psm.csv"))
            with psm_path.open() as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames
                psms = [r for r in reader if f"{r['file']}.{r['scan']}.{r['scan']}" in titles]
            if len(psms) != len(mapping):
                raise ValueError("Input/query mapping mismatch")
            work = stage / "corrected_deepms2" / ds / variant
            work.mkdir(parents=True, exist_ok=True)
            for name in ("msp", "mgf"):
                link = work / name
                if not link.exists():
                    link.symlink_to(source / name, target_is_directory=True)
            with (work / "fixed.psm.csv").open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader(); writer.writerows(psms)
            with (work / "psm_map.tsv").open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(mapping[0]), delimiter="\t")
                writer.writeheader(); writer.writerows(mapping)
            driver = work / "run.R"
            cache = os.environ.get("CONDA_PKGS_DIRS", "pkgs")
            driver.write_text(f'''.libPaths(c(Sys.glob('{cache}/r-*r45*/lib/R/library'), .libPaths()))
source('{ROOT}/tools/DeepMS2-phospho/code/init.R')
setwd('{work}')
source('{matcher}')
file = 'spectral_matching.result.csv'
source('{ROOT}/tools/DeepMS2-phospho/code/scripts/write_result.R')
''')
            receipt = work / "rescore_receipt.json"
            provenance = {"source": str(source), "psms": len(psms), "native_matcher_sha256": hashlib.sha256(native_script.read_bytes()).hexdigest(),
                "corrected_matcher_sha256": hashlib.sha256(corrected.encode()).hexdigest(),
                "fixed_input_sha256": hashlib.sha256((work / "fixed.psm.csv").read_bytes()).hexdigest(),
                "scoring_formula_modified": False, "joint_peak_alignment_rerun": True}
            if receipt.is_file():
                old = json.loads(receipt.read_text())
                if all(old.get(k) == v for k, v in provenance.items()) and old.get("returncode") == 0:
                    print(f"REUSE {ds}/{variant}", flush=True)
                    continue
            print(f"RESCORE {ds}/{variant} psms={len(psms)}", flush=True)
            with (work / "rescore.log").open("w") as log:
                result = subprocess.run([RSCRIPT, str(driver)], stdout=log, stderr=subprocess.STDOUT)
            provenance.update(returncode=result.returncode, completed_at=datetime.now(timezone.utc).isoformat())
            receipt.write_text(json.dumps(provenance, indent=2) + "\n")
            if result.returncode:
                raise RuntimeError(f"Native rescore failed; see {work}/rescore.log")
            jobs.append(provenance)
            print(f"DONE {ds}/{variant}", flush=True)
    (stage / "rescore_jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")


if __name__ == "__main__":
    main()
