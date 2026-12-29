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

import os
from collections import defaultdict
from pathlib import Path
from pipelines.run_localizers.verification_common import ROOT,read_tsv,save,js
from pipelines.run_localizers.recover_source_chains import OUT
from adapters.andromeda.benchmark import run_shard,collect

DS="PXD006722";HERE=OUT/DS;work=HERE/"MaxQuant_v2"
rows=read_tsv(HERE/"input_queue_v2/common/psm_manifest.tsv")
for r in rows:r["dataset"]=DS
groups=defaultdict(list)
for r in rows:groups[r["raw_file"]].append(r)
config=work/"config.json"
js(config,dict(Tolerance=20,ToleranceUnit="ppm",Topx=10,HigherCharges=True,IncludeWater=True,IncludeAmmonia=True))
assembly=work/"build/bin/Localize.dll"
receipts=[]
for raw,psms in groups.items():
    receipts.append(run_shard(raw,psms,work,os.environ.get("DOTNET_BIN", "dotnet"),assembly,config,True))
    print(raw,len(psms),flush=True)
candidates={(r["spectrum_id"],r["candidate_sites"]):r["candidate_id"] for r in read_tsv(HERE/"input_queue_v2/common/candidate_manifest.tsv")}
summary=collect(rows,candidates,work,"recovery_v2_explicit_fixed_heavy_nonphospho")
summary["other_modification_handling"]="explicit fixed positions for oxidation, C CAM and heavy K/R; no nonphospho relocation"
js(work/"completed.json",summary);js(work/"run_receipts.json",receipts)
save(work/"localization_summary.tsv",read_tsv(work/"benchmark/localization_summary.tsv"))
save(work/"candidate_scores.tsv",read_tsv(work/"benchmark/candidate_scores.tsv"))
