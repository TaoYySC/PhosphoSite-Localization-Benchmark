#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"
python pipelines/figures/run_all.py
