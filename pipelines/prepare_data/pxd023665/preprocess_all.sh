#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$SCRIPT_DIR"
while [[ "$CODE" != "/" && ! ( -d "$CODE/src/phosloc" && -d "$CODE/adapters" ) ]]; do
  CODE="$(dirname "$CODE")"
done
if [[ -n "${PHOSLOC_DATA:-}" ]]; then
  DATA="$PHOSLOC_DATA"
elif [[ -d "$(dirname "$CODE")/results" ]]; then
  DATA="$(cd "$(dirname "$CODE")" && pwd)"
else
  DATA=""
  for candidate in "$(dirname "$CODE")"/*; do
    if [[ -d "$candidate/results" && ( -d "$candidate/tools" || -d "$candidate/Figure1_Individual_Plots" ) ]]; then
      DATA="$candidate"
      break
    fi
  done
fi
if [[ -z "$DATA" ]]; then
  printf 'Set PHOSLOC_DATA to the data project root\n' >&2
  exit 2
fi
# Import and audit published identifications, then gate spectrum preparation.
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
cd "$ROOT"
python -m pipelines.prepare_data.pxd023665.fetch_reference
python -m pipelines.prepare_data.pxd023665.preprocess identifications
python -m pipelines.prepare_data.pxd023665.preprocess audit
python -m pipelines.prepare_data.pxd023665.preprocess inventory
python -m pipelines.prepare_data.pxd023665.convert_spectra --workers 3
bash $CODE/pipelines/prepare_data/pxd023665/build_six_tool_inputs.sh
