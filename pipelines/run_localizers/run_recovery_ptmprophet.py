#!/usr/bin/env python3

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

import subprocess
import sys
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js,package
from pipelines.run_localizers.recover_source_chains import OUT
from adapters.ptmprophet.prepare_input import prepare

DS="PXD006722";HERE=OUT/DS
groups=defaultdict(list)
for r in read_tsv(HERE/"input_queue_v2/common/psm_manifest.tsv"):groups[r["run_id"]].append(r)
assets={r["run_id"]:r for r in read_tsv(package(DS)/"common/run_assets.tsv")}
binary=ROOT/"results/PTMProphet/reproduction/build/PTMProphetParser"
receipts=[];summaries=[];candidates=[]
for run,rows in groups.items():
    work=HERE/"PTMProphet_v2"/run;work.mkdir(parents=True,exist_ok=True)
    manifest=work/"psm_manifest.tsv";save(manifest,rows)
    input_path=work/f"{run}.benchmark.pepXML";output=work/"output.mod.pepXML"
    prepare(Namespace(manifest=manifest,mzml=Path(assets[run]["indexed_mzml_path"]),output=input_path,analysis_date="2026-12-01T00:00:00Z"))
    start=time.monotonic()
    reused=(work/"benchmark/localization_summary.tsv").exists()
    if not reused:
        with (work/"run.log").open("w") as f:
            subprocess.run([str(binary),"MINPROB=0","KEEPOLD","EM=2","MAXTHREADS=4","STY:79.966331:-97.976896",str(input_path),str(output)],stdout=f,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,"-m","adapters.ptmprophet.parse_output","--input-dir",str(work),"--output-pepxml",str(output),
        "--output-dir",str(work/"benchmark"),"--parameter-set-id","recovery_v2_fixed_heavy_nonphospho","--ptm-name","STY:79.966331:-97.976896"],check=True,cwd=ROOT)
    summaries.extend(read_tsv(work/"benchmark/localization_summary.tsv"));candidates.extend(read_tsv(work/"benchmark/site_probabilities.tsv"))
    receipts.append(dict(run=run,psms=len(rows),wall_seconds=None if reused else time.monotonic()-start,status="COMPLETED",timing_scope="recovery native+parse or reused native run; not controlled formal timing"))
    print(run,len(rows),flush=True)
save(HERE/"PTMProphet_v2/localization_summary.tsv",summaries);save(HERE/"PTMProphet_v2/candidate_scores.tsv",candidates)
save(HERE/"PTMProphet_v2/run_receipts.csv",receipts)
js(HERE/"PTMProphet_v2/completed.json",dict(input_psms=sum(map(len,groups.values())),summary_rows=len(summaries),candidate_rows=len(candidates),truth_used=False))
