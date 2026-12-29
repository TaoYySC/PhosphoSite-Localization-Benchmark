#!/usr/bin/env python3
"""Materialize truth-blind explicit chemistry and run PhosphoRS on P100 v2."""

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
import csv
import json
import subprocess
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

from pipelines.run_localizers.verification_common import ROOT,save,js,read_tsv,package
from pipelines.run_localizers.recover_source_chains import OUT
from adapters.phosphors.prepare_input import prepare

DS="PXD006722"
HERE=OUT/DS
queue=read_tsv(HERE/"input_queue_v2/benchmark_psm.tsv")
assets={r["run_id"]:r for r in read_tsv(package(DS)/"common/run_assets.tsv")}
groups=defaultdict(list);canonical=[];candidates=[]
names={15.9949:"Oxidation",57.021464:"Carbamidomethyl",8.014199:"Label:13C(6)15N(2)",10.008269:"Label:13C(6)15N(4)"}
for p in queue:
    mods=[]
    for mod in json.loads(p["other_modifications"]):
        matching=[name for mass,name in names.items() if abs(mass-float(mod["mass_delta"]))<.001]
        if len(matching)!=1:raise ValueError("unsupported explicit chemical mass")
        mods.append(dict(position=int(mod["position_1based"]),name=matching[0],mass_delta=float(mod["mass_delta"]),residue=mod["residue"]))
    r=dict(p,benchmark_psm_id=p["psm_id"],other_modifications=json.dumps(mods,separators=(",",":")),
        candidate_combination_count=p["candidate_count"],fragmentation="HCD")
    canonical.append(r);groups[p["run_id"]].append(r)
    for site in p["candidate_sites"].split(";"):
        candidates.append(dict(candidate_id=p["psm_id"]+"|sites="+site,psm_id=p["psm_id"],spectrum_id=p["spectrum_id"],
            candidate_sites=site,peptide_sequence=p["peptide_sequence"],charge=p["charge"],n_phospho=1,other_modifications=r["other_modifications"]))
save(HERE/"input_queue_v2/common/psm_manifest.tsv",canonical)
save(HERE/"input_queue_v2/common/candidate_manifest.tsv",candidates)
receipts=[]
for run,rows in groups.items():
    output=HERE/"PhosphoRS_v2"/run
    manifest=output/"psm_manifest.tsv"
    save(manifest,rows)
    prepare(Namespace(manifest=manifest,mgf=Path(assets[run]["mgf_path"]),output_dir=output,
        max_isoforms=200,max_ptm=20,mass_tolerance=.02,neutral_loss=False,fixed_carbamidomethyl_c=False))
    raw=output/"phosphors.csv"
    root_mount=str(ROOT)+":/work"
    inside="/work/"+str(output.relative_to(ROOT))
    command=["docker","run","--rm","-u",f"{os.getuid()}:{os.getgid()}","-v",root_mount,
        "-w","/work/data/PhosSight/tools/phosphors-mono","mono:6.12.0.182","mono","phosphoRS-mono.exe",
        "-i",inside+"/input.xml","-o",inside+"/phosphors.csv"]
    start=time.monotonic()
    with (output/"run.log").open("w") as f:
        subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
    elapsed=time.monotonic()-start
    subprocess.run([os.environ.get("PHOSLOC_PYTHON", "python"),"-m","adapters.phosphors.parse_output",
        "--input-dir",str(output),"--output-csv",str(raw),"--output-dir",str(output/"benchmark"),
        "--parameter-set-id","recovery_v2_explicit_heavy_fixed_nonphospho"],check=True,cwd=str(ROOT))
    receipts.append(dict(dataset=DS,method="PhosphoRS",run=run,psms=len(rows),wall_seconds=elapsed,
        timing_scope="isolated recovery invocation including docker; not controlled formal resource experiment",status="COMPLETED",source=str(raw)))
    print(run,len(rows),elapsed,flush=True)
save(HERE/"PhosphoRS_v2/run_receipts.csv",receipts)
summaries=[];scores=[]
for run in groups:
    summaries.extend(read_tsv(HERE/"PhosphoRS_v2"/run/"benchmark/localization_summary.tsv"))
    scores.extend(read_tsv(HERE/"PhosphoRS_v2"/run/"benchmark/candidate_scores.tsv"))
save(HERE/"PhosphoRS_v2/localization_summary.tsv",summaries)
save(HERE/"PhosphoRS_v2/candidate_scores.tsv",scores)
js(HERE/"PhosphoRS_v2/completed.json",dict(input_psms=len(queue),summary_rows=len(summaries),candidate_rows=len(scores),
    chemistry="explicit measured-identified heavy K/R, C and oxidation held fixed across all STY phosphosite candidates",truth_used_for_scoring=False))
