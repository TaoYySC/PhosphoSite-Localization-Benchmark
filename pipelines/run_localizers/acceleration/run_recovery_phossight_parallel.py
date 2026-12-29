#!/usr/bin/env python3
"""Run frozen PhosSight components on the isolated P100 recovery queue."""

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

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import os
import subprocess
import time
from argparse import Namespace, ArgumentParser

from pipelines.run_localizers.verification_common import ROOT, read_tsv, save, js, package
from pipelines.run_localizers.recover_source_chains import OUT
from adapters.phossight.pretrained_workflow import prepare

parser=ArgumentParser(description=__doc__)
parser.add_argument('--dataset',default='PXD006722')
parser.add_argument('--input-root',type=__import__('pathlib').Path)
parser.add_argument('--output-root',type=__import__('pathlib').Path)
parser.add_argument('--phosphors-root',type=__import__('pathlib').Path)
parser.add_argument('--components-only',action='store_true')
parser.add_argument('--skip-phosdetect',action='store_true')
args=parser.parse_args()
HERE = OUT / args.dataset
INPUT=args.input_root or HERE / 'input_queue_v2'
DEST = args.output_root or HERE / "PhosSight_v2"
PHOSPHORS=args.phosphors_root or HERE / 'PhosphoRS_v2'
COMP = DEST / "components"
PY = os.environ.get("PHOSLOC_PYTHON", "python")
AUTOPY = os.environ.get("AUTORT_PYTHON", "python")
PDEEPPY = os.environ.get("PDEEP_PYTHON", "python")
NATIVE = ROOT / "tools/PhosSight/PhosSight-DDA/Script"
COMP.mkdir(parents=True, exist_ok=True)
psms = read_tsv(INPUT / "benchmark_psm.tsv")
candidates = read_tsv(INPUT / "common/candidate_manifest.tsv")
for row in candidates:
    seq = list(row["peptide_sequence"])
    seq[int(row["candidate_sites"]) - 1] = seq[int(row["candidate_sites"]) - 1].lower()
    row["phosdetect_peptide"] = "".join(seq)
save(COMP / "candidate_manifest.tsv", candidates)
save(COMP / "benchmark_psm.tsv", psms)
if not (COMP / "preparation_metadata.json").exists():
    prepare(Namespace(candidate_manifest=COMP / "candidate_manifest.tsv",
        benchmark_psm=COMP / "benchmark_psm.tsv", run_assets=(INPUT/'common/run_assets.tsv') if (INPUT/'common/run_assets.tsv').exists() else package(args.dataset) / "common/run_assets.tsv",
        output_dir=COMP, split="all"))
env = dict(os.environ, PYTHONPATH=str(NATIVE / "pDeep3/pDeep3") + ":" + str(CODE) + ":" + str(CODE / "src") + ":" + str(ROOT),
           CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", TF_NUM_INTRAOP_THREADS="8", TF_NUM_INTEROP_THREADS="2")
receipts = []
def run(name, command, expected):
    if expected.exists():
        print(name + ": reuse existing output", flush=True)
        return
    start = time.monotonic()
    with (COMP / (name + ".log")).open("w") as handle:
        subprocess.run(list(map(str, command)), cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
    if not expected.exists():
        raise RuntimeError(name + " did not create expected output")
    receipts.append(dict(component=name,wall_seconds=time.monotonic()-start,
        timing_scope="recovery invocation only, not controlled runtime experiment",output=str(expected)))
    save(COMP / "run_receipts.csv", receipts)
    print(name + ": completed", flush=True)

if not args.skip_phosdetect:
 run("phosdetect", [PY,"-m","adapters.phossight.benchmark","evaluate","--checkpoint",
    NATIVE / "PhosDetect/model/best_model.pth", "--candidate-manifest",COMP / "candidate_manifest.tsv",
    "--benchmark-psm",COMP / "benchmark_psm.tsv","--output-dir",COMP / "phosdetect",
    "--split","all","--device","cpu","--batch-size","1024","--official-pretrained","--max-length","53"],
    COMP / "phosdetect/candidate_scores.tsv")
(COMP / "autort_output").mkdir(exist_ok=True)
run("autort", [AUTOPY,NATIVE / "AutoRT/autort.py","predict","-t",COMP / "autort_input.tsv",
    "-s",NATIVE / "AutoRT/models/ptm_base_model/phosphorylation_sty/model.json",
    "-o",COMP / "autort_output","-p","fullcohort"],COMP / "autort_output/fullcohort.tsv")
run("collect_autort",[PY,"-m","adapters.phossight.pretrained_workflow","collect-autort",
    "--candidate-inputs",COMP / "candidate_inputs.tsv","--predictions",COMP / "autort_output/fullcohort.tsv",
    "--output",COMP / "autort_candidate_scores.tsv"],COMP / "autort_candidate_scores.tsv")
run("pdeep", [PDEEPPY,NATIVE / "pDeep3/Run/run.py",COMP / "pdeep3_zero_shot.cfg",
    COMP / "pdeep3_predictions.txt"],COMP / "pdeep3_predictions.txt")
run("entropy",[PDEEPPY,NATIVE / "pDeep3/SpectralEntropy/program.py",COMP / "pdeep3_input.tsv",
    COMP / "all_observed.mgf",COMP / "pdeep3_predictions.txt",COMP / "pdeep3_entropy.tsv"],COMP / "pdeep3_entropy.tsv")
run("collect_pdeep",[PY,"-m","adapters.phossight.pretrained_workflow","collect-pdeep",
    "--candidate-inputs",COMP / "candidate_inputs.tsv","--entropy-results",COMP / "pdeep3_entropy.tsv",
    "--output",COMP / "pdeep3_candidate_scores.tsv"],COMP / "pdeep3_candidate_scores.tsv")
if args.components_only:
    js(DEST/'components_completed.json',dict(candidates=len(candidates),psms=len(psms),
        official_frozen_pretrained=True,truth_used_for_scoring=False,training_performed=False))
    raise SystemExit(0)
run("fusion",[PY,"-m","adapters.phossight.fuse_candidates",
    "--phosphors-candidates",PHOSPHORS / "candidate_scores.tsv",
    "--phosdetect-candidates",COMP / "phosdetect/candidate_scores.tsv",
    "--autort-candidates",COMP / "autort_candidate_scores.tsv",
    "--pdeep-candidates",COMP / "pdeep3_candidate_scores.tsv",
    "--benchmark-psm",COMP / "benchmark_psm.tsv","--output-dir",DEST,"--split","all"],DEST / "localization_summary.tsv")
summary = read_tsv(DEST / "localization_summary.tsv")
scores = read_tsv(DEST / "candidate_scores.tsv")
assert len(summary)==len(psms) and len(scores)==len(candidates)
js(DEST / "completed.json",dict(input_psms=len(psms),candidate_rows=len(scores),
    truth_used_for_scoring=False,training_performed=False,mode="official pretrained four-component fusion",
    heavy_modifications="native pDeep per-position isotope mods; native sequence-only AutoRT/PhosDetect representations"))
