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
# Run the Oktoberfest paper snapshot (commit 3e0ddcc) with a prepared config.json.
# Usage: run_oktoberfest_paper.sh <run_dir>
set -euo pipefail
repo="$DATA"
run_dir="$(cd "$1" && pwd)"
export PYTHONPATH="$repo/tools/oktoberfest_paper_3e0ddcc"
export PATH="$repo/tools/percolator_docker:$PATH"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcfg}" NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numbacache}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
exec ${OKTOBERFEST_PYTHON:-python} -m oktoberfest \
  -c "$run_dir/config.json"
