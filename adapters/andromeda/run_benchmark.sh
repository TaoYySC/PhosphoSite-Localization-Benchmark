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
set -euo pipefail
ROOT="$DATA"
cd "$ROOT"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${ANDROMEDA_PYTHON:-${PHOSLOC_PYTHON:-python}}
DOTNET_BIN=${DOTNET_BIN:-dotnet}
WORKERS=${ANDROMEDA_WORKERS:-6}
ASSEMBLY=${ANDROMEDA_ASSEMBLY:-$ROOT/results/Andromeda/builds/legacy_benchmark_v2/bin/Localize.dll}
RUN_ID=${ANDROMEDA_RUN_ID:-fullcohort_v1}
if [[ ! -s "$ASSEMBLY" ]]; then
  "$PYTHON" -m adapters.andromeda.build --output-dir "$(dirname "$(dirname "$ASSEMBLY")")" --dotnet "$DOTNET_BIN"
fi
DATASETS=("${@:-}")
if [[ $# == 0 ]]; then
  DATASETS=(
    PXD000138 PXD031171
    PXD006722 PXD007058 PXD014525 PXD028601 PXD008707 PXD013210 PXD004573 PXD000759
  )
fi
SUPPORTED='PXD000138|PXD031171|PXD028601|PXD006722|PXD007058|PXD008707|PXD004573|PXD013210|PXD014525|PXD000759'
for dataset in "${DATASETS[@]}"; do
  case "$dataset" in
    PXD000138|PXD031171|PXD028601|PXD006722|PXD007058|PXD008707|PXD004573|PXD013210|PXD014525|PXD000759) ;;
    *) echo "Unsupported dataset: $dataset (want: ${SUPPORTED})" >&2; exit 2 ;;
  esac
  output="$ROOT/results/Andromeda/$dataset/$RUN_ID"
  mkdir -p "$output/logs"
  "$PYTHON" -m adapters.andromeda.benchmark \
    --dataset "$dataset" --output-dir "$output" --dotnet "$DOTNET_BIN" \
    --assembly "$ASSEMBLY" --workers "$WORKERS" --resume \
    >"$output/logs/workflow.log" 2>&1
  if [[ "$dataset" == PXD000138 ]]; then
    "$PYTHON" $CODE/adapters/andromeda/evaluate_method.py \
      --dataset "$dataset" --pxd000138-scope all \
      --predictions "$output/standardized_predictions.tsv" --output-dir "$output/evaluation" \
      >"$output/logs/evaluation.log" 2>&1
  elif [[ "$dataset" == PXD031171 ]]; then
    "$PYTHON" $CODE/adapters/andromeda/evaluate_method.py \
      --dataset "$dataset" --predictions "$output/standardized_predictions.tsv" \
      --output-dir "$output/evaluation" >"$output/logs/evaluation.log" 2>&1
  else
    echo "Skipping evaluate_method for synthetic DDA $dataset (truth join not wired yet)" \
      | tee "$output/logs/evaluation.log"
  fi
  echo "Completed $dataset: $output"
  if [[ -s "$output/evaluation/metrics.tsv" ]]; then cat "$output/evaluation/metrics.tsv"; fi
done
