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
# Run the paper-snapshot Oktoberfest localization for one staged dataset.
set -euo pipefail
repo="$DATA"
dataset="${1:?dataset}"
run_dir="$repo/Figure5_Prosit_Workspace/runs/$dataset"
export PYTHONPATH="$repo/tools/oktoberfest_paper_3e0ddcc"
export PATH="$repo/tools/percolator_docker:$PATH"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcfg}" NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numbacache}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$run_dir"
log="$run_dir/run.log"
for attempt in $(seq 1 "${MAX_ATTEMPTS:-5}"); do
  echo "attempt $attempt" | tee -a "$run_dir/retry.log"
  if ${OKTOBERFEST_PYTHON:-python} $CODE/adapters/prosit_ptm/oktoberfest_patched.py -c "$run_dir/config.json" >>"$log" 2>&1; then
    if [[ -s "$run_dir/output/results/percolator/localize_scores/rescore.percolator.psms.txt" ]]; then
      echo DONE > "$run_dir/DONE"
      exit 0
    fi
  fi
  echo "attempt $attempt failed" | tee -a "$run_dir/retry.log"
  sleep 20
done
echo "FAILED $dataset" >&2
exit 1
