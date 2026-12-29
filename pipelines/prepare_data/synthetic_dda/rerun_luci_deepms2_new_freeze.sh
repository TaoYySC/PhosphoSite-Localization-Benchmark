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
# Force re-prepare + re-run LuciPHOr2 and DeepMS2 for datasets whose freeze changed.
set -euo pipefail
ROOT="$DATA"
cd "$ROOT"

PYTHON="${PHOSLOC_PYTHON:-python}"
JAVA_IMAGE="eclipse-temurin@sha256:377fe8e36a4b1530d9d52020069367ef44313fa891a82ae102b1016a6a3a72f5"
LUCIPHOR_JAR="$ROOT/tools/luciphor2/luciphor2_1.jar"
RESULT_ROOT="$ROOT/results/three_methods_reproduction"
LOG_ROOT="$RESULT_ROOT/logs"
LOGDIR="$ROOT/results/synthetic_dda_preprocess/tool_adapt_logs"
mkdir -p "$LOG_ROOT" "$LOGDIR"
LOG="$LOGDIR/rerun_luci_deepms2_new_freeze.log"

DATASETS=("$@")
if [[ ${#DATASETS[@]} -eq 0 ]]; then
  DATASETS=(PXD004573 PXD000759)
fi

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

: > "$LOG"
log "start datasets=${DATASETS[*]}"

for dataset in "${DATASETS[@]}"; do
  # --- LuciPHOr2 ---
  work="$RESULT_ROOT/LuciPHOr2/$dataset/full"
  log "LuciPHOr2 prepare $dataset (force)"
  # Keep directory but clear stale outputs so prepare/run are not skipped.
  rm -f "$work/luciphor_results.tsv" "$work/standardized_predictions.tsv"
  rm -f "$work/luciphor_input.tsv" "$work/luciphor2.cfg" "$work/psm_map.tsv"
  "$PYTHON" $CODE/adapters/luciphor/prepare_common_and_luciphor.py \
    --dataset "$dataset" --variant full --output-root "$RESULT_ROOT" \
    2>&1 | tee -a "$LOG"
  log "LuciPHOr2 run $dataset"
  docker run --rm --user "$(id -u):$(id -g)" --memory=20g -v "$ROOT:$ROOT" -w "$ROOT" "$JAVA_IMAGE" \
    java -Xmx16g -jar "$LUCIPHOR_JAR" "$work/luciphor2.cfg" \
    2>&1 | tee -a "$LOG_ROOT/luciphor_run_${dataset}_newfreeze.log" | tee -a "$LOG"
  log "LuciPHOr2 normalize $dataset"
  "$PYTHON" $CODE/adapters/luciphor/normalize_luciphor.py \
    --dataset "$dataset" --variant full \
    2>&1 | tee -a "$LOG"

  # --- DeepMS2 ---
  dwork="$RESULT_ROOT/DeepMS2-phospho/$dataset/full"
  log "DeepMS2 prepare $dataset (force)"
  rm -f "$dwork/standardized_predictions.tsv" \
        "$dwork/spectral_matching_result.csv" \
        "$dwork/${dataset}.full.psm.csv" \
        "$dwork/support_status.tsv"
  "$PYTHON" $CODE/adapters/deepms2/prepare_deepms2.py \
    --dataset "$dataset" --variant full --output-root "$RESULT_ROOT" \
    2>&1 | tee -a "$LOG"
  log "DeepMS2 run $dataset"
  "$PYTHON" $CODE/adapters/deepms2/run_deepms2.py \
    --dataset "$dataset" --variant full --log-dir "$LOG_ROOT" \
    2>&1 | tee -a "$LOG_ROOT/deepms2_run_${dataset}_newfreeze.log" | tee -a "$LOG"
  log "DeepMS2 normalize $dataset"
  "$PYTHON" $CODE/adapters/deepms2/normalize_deepms2.py \
    --dataset "$dataset" --variant full \
    2>&1 | tee -a "$LOG"

  # Verify against freeze
  "$PYTHON" - <<PY
from pathlib import Path
ds="$dataset"
freeze=Path(f"results/{ds}/dl_benchmark_v1/benchmark_psm.tsv")
fn=max(0,sum(1 for _ in open(freeze))-1)
for name, path in [
    ("LuciPHOr2", Path(f"results/three_methods_reproduction/LuciPHOr2/{ds}/full/standardized_predictions.tsv")),
    ("DeepMS2", Path(f"results/three_methods_reproduction/DeepMS2-phospho/{ds}/full/standardized_predictions.tsv")),
]:
    n=max(0,sum(1 for _ in open(path))-1) if path.exists() else None
    print(f"CHECK {ds} {name}: pred={n} freeze={fn} {'OK' if n==fn else 'MISMATCH'}")
PY
done

log "DONE_LUCI_DEEPMS2_NEW_FREEZE"
echo DONE_LUCI_DEEPMS2_NEW_FREEZE
