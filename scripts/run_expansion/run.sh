#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"

python pipelines/diagnostic_evidence/run_theoretical_feature_analysis.py
bash pipelines/diagnostic_evidence/run_spectral_evidence.sh
python pipelines/diagnostic_evidence/recompute_strict_disagreement.py
python pipelines/evidence_recovery/build_strict_cohorts.py
python pipelines/evidence_integration/build_features.py
