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
# Run PhosSight paper-native prepare → AutoRT/PhosDetect/pDeep → collect for one dataset.
set -euo pipefail
ROOT="$DATA"
DS="${1:?usage: run_phossight_paper_native.sh <PXD>}"
cd "$ROOT"

PHOSST="${PHOSST_PYTHON:-python}"
AUTORT_PYTHON="${AUTORT_PYTHON:-python}"
PDEEP_PYTHON="${PDEEP_PYTHON:-python}"
ADAPTER=adapters/phossight/paper_native_workflow.py
AUTORT=tools/PhosSight/PhosSight-DDA/Script/AutoRT/autort.py
AUTORT_MODEL=tools/PhosSight/PhosSight-DDA/Script/AutoRT/models/ptm_base_model/phosphorylation_sty/model.json
PHOSDETECT=tools/PhosSight/PhosSight-DDA/Script/PhosDetect/code/program_predict.py
PHOSDETECT_MODEL=tools/PhosSight/PhosSight-DDA/Script/PhosDetect/model/best_model.pth
PDEEP_RUN=tools/PhosSight/PhosSight-DDA/Script/pDeep3/Run/run.py
PDEEP_ENTROPY=tools/PhosSight/PhosSight-DDA/Script/pDeep3/SpectralEntropy/program.py
PDEEP_PACKAGE=tools/PhosSight/PhosSight-DDA/Script/pDeep3/pDeep3

SEARCH="$ROOT/results/$DS/formal/unified_search/formal/primary"
OUT="$ROOT/results/$DS/benchmark_inputs/msfragger_primary/native/phossight_paper_native"
RUNS="$OUT/runs"
GLOBAL="$OUT/global"
LOGS="$OUT/logs"
COMPONENTS="$ROOT/results/$DS/benchmark_inputs/msfragger_primary/native/phossight_components"

if [[ ! -d "$SEARCH/runs" ]]; then
  echo "MISSING_SEARCH $DS ($SEARCH/runs)" >&2
  exit 2
fi

mkdir -p "$RUNS" "$GLOBAL/autort" "$GLOBAL/pdeep3" "$GLOBAL/phosdetect" "$GLOBAL/input" "$LOGS" "$COMPONENTS"

echo "PREPARE_$DS"
PREPARE_JOBS="${PREPARE_JOBS:-8}"
shopt -s nullglob
prepare_one() {
  local tsv="$1"
  local run run_out pin mgf
  run="$(basename "$tsv" .primary.tsv)"
  run_out="$RUNS/$run/input"
  mkdir -p "$run_out"
  if [[ -s "$run_out/preparation_metadata.json" ]]; then
    echo "skip prepare $run"
  else
    pin="$SEARCH/runs/${run}.primary.pin"
    mgf="$SEARCH/runs/${run}.primary.mgf"
    if [[ ! -s "$mgf" ]]; then
      mgf="$ROOT/results/$DS/formal/spectra/$run/${run}.mgf"
    fi
    "$PHOSST" "$ADAPTER" prepare-run \
      --search-tsv "$tsv" \
      --pin "$pin" \
      --mgf "$mgf" \
      --run-id "$run" \
      --output-dir "$run_out" \
      >"$LOGS/prepare_${run}.log" 2>&1
  fi
  mkdir -p "$COMPONENTS/$run"
  cp -f "$run_out"/* "$COMPONENTS/$run/" 2>/dev/null || true
}
export -f prepare_one
export RUNS SEARCH ROOT PHOSST ADAPTER LOGS COMPONENTS
mapfile -t PREPARE_TSVS < <(ls "$SEARCH"/runs/*.primary.tsv 2>/dev/null || true)
if [[ ${#PREPARE_TSVS[@]} -eq 0 ]]; then
  echo "NO_PRIMARY_TSV $DS" >&2
  exit 3
fi
printf '%s\n' "${PREPARE_TSVS[@]}" | xargs -d '\n' -P "$PREPARE_JOBS" -n 1 bash -c 'prepare_one "$1"' _

echo "COMBINE_$DS"
"$PHOSST" "$ADAPTER" combine-runs \
  --mapping-glob "$RUNS/*/input/psm_mapping.tsv" \
  --output-dir "$GLOBAL/input" \
  >"$LOGS/combine.log" 2>&1

echo "AUTORT_$DS"
"$AUTORT_PYTHON" "$AUTORT" predict \
  -t "$GLOBAL/input/autort_input.tsv" \
  -s "$AUTORT_MODEL" \
  -o "$GLOBAL/autort" \
  -p all \
  >"$LOGS/autort.log" 2>&1

echo "PHOSDETECT_$DS"
# PhosDetect needs the PhosST torch env and -m/-p/-o flags (not --model/--input).
"$PHOSST" "$PHOSDETECT" \
  -m "$PHOSDETECT_MODEL" \
  -p "$GLOBAL/input/phosdetect_input.tsv" \
  -o "$GLOBAL/phosdetect/predictions.tsv" \
  >"$LOGS/phosdetect.log" 2>&1

echo "PDEEP_$DS"
export PYTHONPATH="$ROOT/$PDEEP_PACKAGE:$CODE:$CODE/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PDEEP_PYTHON" "$PDEEP_RUN" \
  "$GLOBAL/input/pdeep3_zero_shot.cfg" \
  "$GLOBAL/pdeep3/predictions.txt" \
  >"$LOGS/pdeep3_predict.log" 2>&1
"$PDEEP_PYTHON" "$PDEEP_ENTROPY" \
  "$GLOBAL/input/pdeep3_input.tsv" \
  "$GLOBAL/input/observed.mgf" \
  "$GLOBAL/pdeep3/predictions.txt" \
  "$GLOBAL/pdeep3/entropy.tsv" \
  >"$LOGS/pdeep3_entropy.log" 2>&1

echo "COLLECT_$DS"
autort_pred="$GLOBAL/autort/all.tsv"
if [[ ! -s "$autort_pred" ]]; then
  # AutoRT may write all_evaluate.csv / shard csv; prefer concatenated tsv if present
  autort_pred="$(ls -1 "$GLOBAL/autort"/*.tsv 2>/dev/null | head -1 || true)"
fi
"$PHOSST" "$ADAPTER" collect-run \
  --psm-mapping "$GLOBAL/input/psm_mapping.tsv" \
  --autort-predictions "$autort_pred" \
  --pdeep-entropy "$GLOBAL/pdeep3/entropy.tsv" \
  --phosdetect-predictions "$GLOBAL/phosdetect/predictions.tsv" \
  --output "$GLOBAL/percolator_features.tsv" \
  >"$LOGS/collect.log" 2>&1

echo "DONE_$DS"
