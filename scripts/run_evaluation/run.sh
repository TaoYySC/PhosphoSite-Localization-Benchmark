#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"

python pipelines/localization_benchmark/merge_prosit_ptm.py
python pipelines/localization_benchmark/recompute_strict_accuracy.py
python pipelines/evidence_integration/fit_evaluate.py
python pipelines/external_evaluation/validation/evaluate_external.py
python pipelines/figures/run_all.py
