#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"

python scripts/download_tools.py --download
python scripts/download_datasets_and_weights.py --download
