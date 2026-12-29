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
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"

ROOT="$DATA"
FORMAL="$ROOT/results/PXD031171/formal"
PACKAGE="$ROOT/results/PXD031171/benchmark_inputs/published_comet_lda"

cd "$ROOT"
python -m pipelines.prepare_data.pxd031171.preprocess assets

python -m pipelines.prepare_data.benchmark_inputs.prepare_common \
  --benchmark "$FORMAL/benchmark/main_six_tool_benchmark.tsv" \
  --spectrum-index "$FORMAL/data/spectrum_index.tsv" \
  --run-assets "$FORMAL/data/run_assets.tsv" \
  --output-dir "$PACKAGE" \
  --engine "Comet-LDA" \
  --cohort "published_run_level_1pct_fdr"

mkdir -p "$PACKAGE/features"
cp "$FORMAL/features/engine_psm.tsv" "$PACKAGE/features/engine_psm.tsv"

python -m pipelines.prepare_data.benchmark_inputs.build_candidate_ions \
  --package "$PACKAGE"

python -m pipelines.prepare_data.benchmark_inputs.materialize_tool_inputs \
  --package "$PACKAGE" \
  --methods phosphors,ascorepro,ptmprophet,deepflr,phossight,prositptm
