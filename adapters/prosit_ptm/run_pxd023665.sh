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
# Run the paper-snapshot Oktoberfest feature generation for PXD023665 until the candidate feature table exists.
# The percolator localization training that follows needs search decoys; the MaxQuant cohort has none, so the run is
# complete once rescore.tab is merged and the localization scores are produced by score_pxd023665.py.
set -uo pipefail
repo="$DATA"
run_dir="$repo/Figure5_Prosit_Workspace/runs/PXD023665"
export PYTHONPATH="$repo/tools/oktoberfest_paper_3e0ddcc"
export PATH="$repo/tools/percolator_docker:$PATH"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcfg}" NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numbacache}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
for attempt in $(seq 1 "${MAX_ATTEMPTS:-12}"); do
  echo "attempt $attempt" | tee -a "$run_dir/retry.log"
  ${OKTOBERFEST_PYTHON:-python} "$CODE/adapters/prosit_ptm/oktoberfest_patched.py" -c "$run_dir/config.json" >>"$run_dir/run.log" 2>&1
  if [[ -s "$run_dir/output/results/percolator/rescore.tab" && -e "$run_dir/output/proc/percolator_prepare_tab_prosit.done" ]]; then
    echo FEATURES_DONE | tee -a "$run_dir/retry.log"; exit 0
  fi
  echo "attempt $attempt incomplete" | tee -a "$run_dir/retry.log"
  sleep 20
done
echo FAILED_PXD023665 | tee -a "$run_dir/retry.log"; exit 1
