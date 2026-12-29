#!/usr/bin/env python3
"""Run native LuciPHOr2 with per-PSM absolute heavy-label masses."""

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

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from pyteomics.mass import std_aa_mass
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,package
from pipelines.run_localizers.recover_source_chains import OUT

DS="PXD006722";HERE=OUT/DS
work=HERE/"native_reproduction/LuciPHOr2"/DS/"full"
work.mkdir(parents=True,exist_ok=True);spectra=work/"spectra";spectra.mkdir(exist_ok=True)
rows=read_tsv(HERE/"input_queue_v2/benchmark_psm.tsv")
assets={r["run_id"]:r for r in read_tsv(package(DS)/"common/run_assets.tsv")}
groups=defaultdict(list)
for r in rows:groups[r["run_id"]].append(r)
inputs=[];mapping=[]
for run,psms in groups.items():
    wanted={r["native_scan"]:r for r in psms};found=set();block=[];scan=None
    with Path(assets[run]["mgf_path"]).open() as f,(spectra/(run+".mgf")).open("w") as out:
        for line in f:
            if line.startswith("BEGIN IONS"):block=[line];scan=None
            elif block:
                block.append(line)
                if line.startswith("SCANS="):scan=line.strip().split("=",1)[1]
                if line.startswith("END IONS"):
                    if scan in wanted:
                        p=wanted[scan];found.add(scan)
                        for b in block:
                            out.write(f"TITLE={run}.{scan}.{scan}.{p['charge']}\n" if b.startswith("TITLE=") else b)
                    block=[]
    if found!=set(wanted):raise ValueError("missing actual MGF scans")
    for p in psms:
        mods=[]
        site=int(p["candidate_sites"].split(";")[0]);aa=p["peptide_sequence"][site-1]
        mods.append(f"{site-1}={std_aa_mass[aa]+79.966331:.6f}")
        for m in json.loads(p["other_modifications"]):
            mods.append(f"{int(m['position_1based'])-1}={std_aa_mass[m['residue']]+float(m['mass_delta']):.6f}")
        score=1-float(p["identification_PEP"])
        inputs.append([run+".mgf",p["native_scan"],p["charge"],str(score),p["peptide_sequence"],",".join(mods)])
        mapping.append(dict(psm_id=p["psm_id"],raw_file=p["raw_file"],scan=p["native_scan"],charge=p["charge"],specId=f"{run}.{p['native_scan']}.{p['native_scan']}.{p['charge']}"))
(work/"luciphor_input.tsv").write_text("".join("\t".join(row)+"\n" for row in inputs));save(work/"psm_map.tsv",mapping)
template=(ROOT/"results/three_methods_reproduction/LuciPHOr2/PXD006722/full/luciphor2.cfg").read_text()
import re
replace={"SPECTRUM_PATH":str(spectra),"INPUT_DATA":str(work/"luciphor_input.tsv"),"OUTPUT_FILE":str(work/"luciphor_results.tsv"),
    "MIN_NUM_PSMS_MODEL":"50","MAX_CHARGE_STATE":str(max(int(r["charge"]) for r in rows))}
for key,value in replace.items():template=re.sub(r"^"+key+r"\s*=.*$",key+" = "+value,template,flags=re.M)
template=re.sub(r"^FIXED_MOD\s*=.*$","",template,flags=re.M)
template+="\nVAR_MOD = C 57.021464\nVAR_MOD = K 8.014199\nVAR_MOD = R 10.008269\n"
config=work/"luciphor2.cfg";config.write_text(template)
start=time.monotonic()
inside="/work/"+str(config.relative_to(ROOT))
with (work/"run.log").open("w") as f:
    subprocess.run(["docker","run","--rm","-u",f"{os.getuid()}:{os.getgid()}","-v",str(ROOT)+":/work","-v",str(ROOT)+":"+str(ROOT),
        "-w","/work","eclipse-temurin:8-jre","java","-Xmx8g","-jar","/work/tools/luciphor2/luciphor2_1.jar",inside],stdout=f,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,"-m","adapters.luciphor.normalize_luciphor","--dataset",DS,"--variant","full",
    "--output-root",str(HERE/"native_reproduction")],check=True,cwd=ROOT)
js(HERE/"LuciPHOr2_v2/completed.json",dict(input_psms=len(rows),wall_seconds=time.monotonic()-start,
    output=str(work/"standardized_predictions.tsv"),explicit_heavy_modifications=True,formula_changed=False,
    initial_phosphosite="deterministic first candidate only; truth not read",complete_candidate_scores_exported=False))
