#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"

python pipelines/evidence_integration/fit_evaluate.py
python pipelines/evidence_integration/ablation.py
python adapters/prosit_ptm/extract_scores.py
python pipelines/external_evaluation/validation/evaluate_external.py
python pipelines/external_evaluation/validation/analyze_external_groups.py
python pipelines/external_evaluation/u2os/nine_tools_tpe.py
python pipelines/external_evaluation/u2os/summarize_native_rule_tpe.py
python pipelines/external_evaluation/prosit_22ptm.py
python pipelines/statistics/paired_statistics.py
