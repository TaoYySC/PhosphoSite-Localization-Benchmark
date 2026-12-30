#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"
OKTOBERFEST_PYTHON="${OKTOBERFEST_PYTHON:-python}"
export OKTOBERFEST_PYTHON

stage="${1:-all}"

prepare_primary() {
  local runs=()
  local run
  mapfile -t pepxmls < <(printf '%s\n' "$PHOSLOC_DATA"/results/PXD000138/formal/unified_search/formal/primary/runs/*.primary.pepXML)
  for pepxml in "${pepxmls[@]}"; do
    run="$(basename "$pepxml" .primary.pepXML)"
    runs+=("$run")
  done
  python adapters/prosit_ptm/prepare_run.py \
    --pepxml-dir "$PHOSLOC_DATA/results/PXD000138/formal/unified_search/formal/primary/runs" \
    --spectra-dir "$PHOSLOC_DATA/results/PXD000138/formal/spectra" \
    --runs "${runs[@]}" \
    --output-dir "$PHOSLOC_DATA/results/PXD000138/paper_localization_v1/full_96_runs"

  python adapters/prosit_ptm/prepare_pxd031171.py \
    --identifications "$PHOSLOC_DATA/results/PXD031171/formal/identifications/published_comet_lda_psm.tsv" \
    --spectra-dir "$PHOSLOC_DATA/results/PXD031171/formal/spectra" \
    --runs ea06331 ea06335 ea06339 \
    --output-dir "$PHOSLOC_DATA/results/PXD031171/paper_localization_v1/main_3_runs_unfiltered"

  python adapters/prosit_ptm/stage_runs.py
  python adapters/prosit_ptm/stage_pxd023665.py
}

run_if_needed() {
  local run_dir="$1"
  local done_file="$run_dir/output/results/percolator/localize_scores/rescore.percolator.psms.txt"
  if [[ -s "$done_file" ]]; then
    echo "Prosit already present: $run_dir"
    return 0
  fi
  bash adapters/prosit_ptm/run_oktoberfest_paper.sh "$run_dir"
}

run_primary() {
  run_if_needed "$PHOSLOC_DATA/results/PXD000138/paper_localization_v1/full_96_runs"
  run_if_needed "$PHOSLOC_DATA/results/PXD031171/paper_localization_v1/main_3_runs_unfiltered"
}

run_additional() {
  local pxd
  for pxd in PXD007058 PXD014525 PXD028601 PXD008707 PXD013210 PXD000759; do
    bash adapters/prosit_ptm/run_dataset.sh "$pxd"
  done
}

run_u2os() {
  bash adapters/prosit_ptm/run_pxd023665.sh
}

evaluate_primary() {
  local prepared="$PHOSLOC_DATA/results/nine_method_benchmark/manuscript_prepared_inputs"
  if [[ ! -s "$prepared/PXD000138/evaluation_cohort.tsv" || ! -s "$prepared/PXD031171/evaluation_cohort.tsv" ]]; then
    python pipelines/prepare_data/assemble_localization_inputs.py
  fi
  python adapters/prosit_ptm/evaluate_paper_localization.py \
    --benchmark-psm "$prepared/PXD000138/evaluation_cohort.tsv" \
    --localized-psms "$PHOSLOC_DATA/results/PXD000138/paper_localization_v1/full_96_runs/output/results/percolator/localize_phospho/rescore.percolator_with_prob.psms.txt" \
    --output-dir "$PHOSLOC_DATA/results/PXD000138/paper_localization_v1/full_96_runs/evaluation"

  python adapters/prosit_ptm/evaluate_paper_localization.py \
    --benchmark-psm "$prepared/PXD031171/evaluation_cohort.tsv" \
    --localized-psms "$PHOSLOC_DATA/results/PXD031171/paper_localization_v1/main_3_runs_unfiltered/output/results/percolator/localize_phospho/rescore.percolator_with_prob.psms.txt" \
    --output-dir "$PHOSLOC_DATA/results/PXD031171/paper_localization_v1/main_3_runs_unfiltered/evaluation"
}

case "$stage" in
  prepare) prepare_primary ;;
  primary) run_primary ;;
  additional) run_additional ;;
  u2os) run_u2os ;;
  evaluate) evaluate_primary ;;
  all)
    prepare_primary
    run_primary
    evaluate_primary
    run_additional
    run_u2os
    ;;
  *)
    echo "usage: bash scripts/run_prosit/run.sh prepare|primary|additional|u2os|evaluate|all" >&2
    exit 2
    ;;
esac
