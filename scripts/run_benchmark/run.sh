#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"

stage="${1:-}"
case "$stage" in
  prepare)
    python pipelines/mapping_validation/build_mapping_evidence.py

    bash pipelines/prepare_data/pxd000138/convert_spectra.sh
    bash pipelines/prepare_data/pxd000138/run_formal_search.sh

    bash pipelines/prepare_data/pxd031171/convert_main_spectra.sh
    python pipelines/prepare_data/pxd031171/preprocess.py all
    bash pipelines/prepare_data/pxd031171/build_six_tool_inputs.sh

    for pxd in PXD000759 PXD007058 PXD008707 PXD013210 PXD014525 PXD028601; do
      bash pipelines/prepare_data/synthetic_dda/run_dataset.sh "$pxd"
    done

    bash pipelines/prepare_data/pxd023665/preprocess_all.sh

    python pipelines/prepare_data/assemble_localization_inputs.py
    ;;
  localize)
    python pipelines/prepare_data/assemble_localization_inputs.py
    python pipelines/run_localizers/run_unified_rerun.py
    bash pipelines/run_localizers/run_nine_tools.sh
    ;;
  merge)
    python pipelines/localization_benchmark/assemble_nine_method_tables.py
    python pipelines/localization_benchmark/merge_prosit_ptm.py
    python pipelines/localization_benchmark/recompute_strict_accuracy.py
    ;;
  *)
    echo "usage: bash scripts/run_benchmark/run.sh prepare|localize|merge" >&2
    exit 2
    ;;
esac
