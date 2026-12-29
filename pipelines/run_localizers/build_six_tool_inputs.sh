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
# Prepare prediction inputs only; never run localization or invent truth labels.
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
INPUT="$ROOT/results/PXD023665/preprocessing"
PACKAGE="$ROOT/results/PXD023665/benchmark_inputs/published_maxquant_candidates"
cd "$ROOT"
python -m pipelines.prepare_data.pxd023665.preprocess assets
python -m pipelines.prepare_data.benchmark_inputs.prepare_common \
  --benchmark "$INPUT/candidate_cohorts/main_singlephospho_psms.tsv" \
  --spectrum-index "$INPUT/data/spectrum_index.tsv" \
  --run-assets "$INPUT/data/run_assets.tsv" \
  --output-dir "$PACKAGE" --engine Andromeda \
  --cohort published_maxquant_msms_candidate_cohort_not_recomputed_qvalue
python -m pipelines.prepare_data.benchmark_inputs.build_candidate_ions --package "$PACKAGE"
python -m pipelines.prepare_data.benchmark_inputs.materialize_tool_inputs --package "$PACKAGE" \
  --methods phosphors,ascorepro,ptmprophet,deepflr,phossight,prositptm
python -m pipelines.prepare_data.pxd023665.prepare_phossight --package "$PACKAGE"
python -m pipelines.prepare_data.pxd023665.verify_inputs
