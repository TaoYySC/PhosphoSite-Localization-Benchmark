#!/usr/bin/env python3
"""Native AScore rerun with explicit fixed heavy/nonphospho modifications."""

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

import os
import json
import subprocess
import sys
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,package,digest
from pipelines.run_localizers.recover_source_chains import OUT
from pipelines.run_localizers.prepare_ascore_mzml import convert_one
from adapters.ascorepro.prepare_input import prepare

DS="PXD006722"
HERE=OUT/DS
pkg=HERE/"input_queue_v2"
rows=read_tsv(pkg/"common/psm_manifest.tsv")
groups=defaultdict(list)
for r in rows:groups[r["run_id"]].append(r)
assets={r["run_id"]:r for r in read_tsv(package(DS)/"common/run_assets.tsv")}
binary=ROOT/"results/AScorePro/benchmark_patched/build/AScorePro.dll"
receipts=[];summaries=[];scores=[]
for run,psms in groups.items():
    native=pkg/"native/ascorepro"/run
    work=HERE/"AScorePro_v2"/run
    work.mkdir(parents=True,exist_ok=True)
    manifest=native/"psm_manifest.tsv";save(manifest,psms)
    scans=HERE/"AScorePro_v2/spectra"/run/f"{run}.ascorepro.mzML"
    prepare(Namespace(manifest=manifest,output_dir=native,scans_path=str(scans),
        tool_output_path=str(work/"top_summary.tsv"),tool_peptides_path=str(native/"peptides.tsv"),
        tool_candidate_output_path=str(work/"native_candidates.tsv"),tool_error_output_path=str(work/"errors.tsv"),max_peptides=1000))
    conversion=convert_one(assets[run],pkg,HERE/"AScorePro_v2/spectra")
    start=time.monotonic()
    with (work/"run.log").open("w") as f:
        subprocess.run([os.environ.get("DOTNET_BIN", "dotnet"),str(binary),"-j",str(native/"options.json")],stdout=f,stderr=subprocess.STDOUT,check=True)
    elapsed=time.monotonic()-start
    subprocess.run([sys.executable,"-m","adapters.ascorepro.parse_patched_output","--input-dir",str(native),
        "--top-output",str(work/"top_summary.tsv"),"--candidate-output",str(work/"native_candidates.tsv"),
        "--error-output",str(work/"errors.tsv"),"--output-dir",str(work/"benchmark"),
        "--parameter-set-id","recovery_v2_fixed_heavy_nonphospho_source_windows"],check=True,cwd=ROOT)
    summaries.extend(read_tsv(work/"benchmark/localization_summary.tsv"))
    scores.extend(read_tsv(work/"benchmark/candidates.tsv"))
    receipts.append(dict(dataset=DS,method="AScorePro",run=run,psms=len(psms),wall_seconds=elapsed,
        binary_sha256=digest(binary),source_scan_window_conversion=json.dumps(conversion),status="COMPLETED",timing_scope="native invocation; controlled formal resource experiment still separate"))
    print(run,len(psms),elapsed,flush=True)
save(HERE/"AScorePro_v2/localization_summary.tsv",summaries)
save(HERE/"AScorePro_v2/candidate_scores.tsv",scores)
save(HERE/"AScorePro_v2/run_receipts.csv",receipts)
js(HERE/"AScorePro_v2/completed.json",dict(input_psms=len(rows),summary_rows=len(summaries),candidate_rows=len(scores),
    formula_changed=False,nonphospho_labels_kept_at_input_positions=True,phospho_candidates="all STY",truth_used=False))
