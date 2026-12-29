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
# Rebuild PhosphoRS + AutoRT/pDeep for current freeze, then normalize DeepRescore2.
# Written as a file script so Tab IFS is not mangled by nested bash -lc quoting.
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
cd "$ROOT"

PYTHON="${PHOSLOC_PYTHON:-python}"
LOGDIR="$ROOT/results/synthetic_dda_preprocess/tool_adapt_logs"
MONO_IMAGE="${MONO_IMAGE:-mono:6.12.0.182}"
PHOS_DIR="${PHOS_DIR:-data/PhosSight/tools/phosphors-mono}"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/deeprescore2_fix_rerun.log"

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

run_phosphors_dataset() {
  local ds="$1"
  local pkg="$ROOT/results/$ds/benchmark_inputs/msfragger_primary"
  local out="$pkg/native/phosphors"
  local assets="$pkg/common/run_assets.tsv"

  log "rematerialize phosphors inputs $ds"
  "$PYTHON" -m pipelines.prepare_data.benchmark_inputs.materialize_tool_inputs \
    --package "$pkg" --methods phosphors | tee -a "$LOG"

  find "$out" -path "*/benchmark/candidate_scores.tsv" -delete 2>/dev/null || true
  find "$out" -path "*/raw/phosphors.csv" -delete 2>/dev/null || true
  rm -f "$out/candidate_scores.tsv"

  # Force component rebuild for current freeze denominator.
  rm -f "$pkg/native/phossight_components/autort_candidate_scores.tsv"
  rm -f "$pkg/native/phossight_components/pdeep3_candidate_scores.tsv"
  rm -f "$pkg/native/phossight_components/preparation_metadata.json"
  rm -rf "$pkg/native/phossight_components/autort_output"
  rm -f "$pkg/native/phossight_components/pdeep3_predictions.txt"
  rm -f "$pkg/native/phossight_components/pdeep3_entropy.tsv"

  log "PhosphoRS $ds"
  local raw_file run_id
  local rel_out="results/$ds/benchmark_inputs/msfragger_primary/native/phosphors"
  while IFS="$(printf '\t')" read -r raw_file run_id _rest; do
    [[ "${raw_file:-}" == "raw_file" || -z "${run_id:-}" ]] && continue
    local input_rel="$rel_out/$run_id"
    local input="$ROOT/$input_rel"
    if [[ ! -f "$input/input.xml" ]]; then
      echo "skip $run_id no input.xml" | tee -a "$LOG"
      continue
    fi
    mkdir -p "$input/raw" "$input/benchmark"
    if [[ ! -s "$input/benchmark/candidate_scores.tsv" ]]; then
      docker run --rm --user "$(id -u):$(id -g)" \
        -v "$ROOT:/work" -w "/work/$PHOS_DIR" "$MONO_IMAGE" \
        mono phosphoRS-mono.exe \
        -i "/work/$input_rel/input.xml" \
        -o "/work/$input_rel/raw/phosphors.csv" \
        || { echo "WARN phosphors exec $ds $run_id" | tee -a "$LOG"; continue; }
      "$PYTHON" -m adapters.phosphors.parse_output \
        --input-dir "$input" \
        --output-csv "$input/raw/phosphors.csv" \
        --output-dir "$input/benchmark" \
        --parameter-set-id synthetic_dda_hcd \
        || echo "WARN parse $ds $run_id" | tee -a "$LOG"
    fi
  done < "$assets"

  "$PYTHON" - <<PY
import csv
from pathlib import Path
out = Path("$out")
paths = sorted(out.glob("*/benchmark/candidate_scores.tsv"))
rows = []
fields = None
for path in paths:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if fields is None:
            fields = reader.fieldnames
        rows.extend(list(reader))
if not fields:
    raise SystemExit(f"no phosphors candidate_scores produced under {out}")
combined = out / "candidate_scores.tsv"
with combined.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
print(f"wrote {combined} rows={len(rows)} runs={len(paths)}")
PY

  log "components+normalize $ds"
  bash "$ROOT/$CODE/pipelines/prepare_data/synthetic_dda/run_phossight_components_deeprescore.sh" "$ds" \
    2>&1 | tee -a "$LOG" || {
      echo "FAIL components $ds" | tee -a "$LOG"
      return 1
    }
}

DATASETS=("$@")
if [[ ${#DATASETS[@]} -eq 0 ]]; then
  DATASETS=(PXD004573 PXD000759)
fi
: > "$LOG"
log "DeepRescore2 rebuild start (file script) datasets=${DATASETS[*]}"
fail=0
for ds in "${DATASETS[@]}"; do
  if ! run_phosphors_dataset "$ds"; then
    fail=1
  fi
done
if [[ "$fail" -eq 0 ]]; then
  log "DONE_DEEPRESCRE2_FIX"
  echo DONE_DEEPRESCRE2_FIX
else
  log "DONE_DEEPRESCRE2_FIX_WITH_ERRORS"
  echo DONE_DEEPRESCRE2_FIX_WITH_ERRORS
  exit 1
fi
