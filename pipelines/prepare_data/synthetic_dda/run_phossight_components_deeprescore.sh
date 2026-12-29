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
# Build AutoRT/pDeep candidate scores into native/phossight_components for DeepRescore2.
set -euo pipefail
ROOT="$DATA"
DS="${1:?usage: run_phossight_components_deeprescore.sh <PXD>}"
cd "$ROOT"

PHOSLOC="${PHOSLOC_PYTHON:-python}"
AUTORT_PYTHON="${AUTORT_PYTHON:-python}"
PDEEP_PYTHON="${PDEEP_PYTHON:-python}"

PACKAGE="$ROOT/results/$DS/benchmark_inputs/msfragger_primary"
DL="$ROOT/results/$DS/dl_benchmark_v1"
COMPONENTS="$PACKAGE/native/phossight_components"
LOGS="$COMPONENTS/logs"
mkdir -p "$COMPONENTS" "$LOGS"

if [[ ! -s "$PACKAGE/common/candidate_manifest.tsv" ]]; then
  echo "MISSING_PACKAGE $DS" >&2
  exit 2
fi

if [[ ! -s "$COMPONENTS/preparation_metadata.json" ]]; then
  "$PHOSLOC" -m adapters.phossight.pretrained_workflow prepare \
    --candidate-manifest "$PACKAGE/common/candidate_manifest.tsv" \
    --benchmark-psm "$DL/benchmark_psm.tsv" \
    --run-assets "$PACKAGE/common/run_assets.tsv" \
    --output-dir "$COMPONENTS" --split all \
    >"$LOGS/prepare.log" 2>&1
fi

AUTORT=tools/PhosSight/PhosSight-DDA/Script/AutoRT/autort.py
AUTORT_MODEL=tools/PhosSight/PhosSight-DDA/Script/AutoRT/models/ptm_base_model/phosphorylation_sty/model.json
if [[ ! -s "$COMPONENTS/autort_output/fullcohort.tsv" ]]; then
  mkdir -p "$COMPONENTS/autort_output"
  "$AUTORT_PYTHON" "$AUTORT" predict \
    -t "$COMPONENTS/autort_input.tsv" -s "$AUTORT_MODEL" \
    -o "$COMPONENTS/autort_output" -p fullcohort \
    >"$LOGS/autort.log" 2>&1
fi
if [[ ! -s "$COMPONENTS/autort_candidate_scores.tsv" ]]; then
  "$PHOSLOC" -m adapters.phossight.pretrained_workflow collect-autort \
    --candidate-inputs "$COMPONENTS/candidate_inputs.tsv" \
    --predictions "$COMPONENTS/autort_output/fullcohort.tsv" \
    --output "$COMPONENTS/autort_candidate_scores.tsv" \
    >"$LOGS/autort_collect.log" 2>&1
fi

PDEEP_RUN=tools/PhosSight/PhosSight-DDA/Script/pDeep3/Run/run.py
PDEEP_ENTROPY=tools/PhosSight/PhosSight-DDA/Script/pDeep3/SpectralEntropy/program.py
PDEEP_PACKAGE=tools/PhosSight/PhosSight-DDA/Script/pDeep3/pDeep3
export PYTHONPATH="$ROOT/$PDEEP_PACKAGE:$CODE:$CODE/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -s "$COMPONENTS/pdeep3_predictions.txt" ]]; then
  "$PDEEP_PYTHON" "$PDEEP_RUN" \
    "$COMPONENTS/pdeep3_zero_shot.cfg" "$COMPONENTS/pdeep3_predictions.txt" \
    >"$LOGS/pdeep3_predict.log" 2>&1
fi
if [[ ! -s "$COMPONENTS/pdeep3_entropy.tsv" ]]; then
  "$PDEEP_PYTHON" "$PDEEP_ENTROPY" \
    "$COMPONENTS/pdeep3_input.tsv" "$COMPONENTS/all_observed.mgf" \
    "$COMPONENTS/pdeep3_predictions.txt" "$COMPONENTS/pdeep3_entropy.tsv" \
    >"$LOGS/pdeep3_entropy.log" 2>&1
fi
if [[ ! -s "$COMPONENTS/pdeep3_candidate_scores.tsv" ]]; then
  "$PHOSLOC" -m adapters.phossight.pretrained_workflow collect-pdeep \
    --candidate-inputs "$COMPONENTS/candidate_inputs.tsv" \
    --entropy-results "$COMPONENTS/pdeep3_entropy.tsv" \
    --output "$COMPONENTS/pdeep3_candidate_scores.tsv" \
    >"$LOGS/pdeep3_collect.log" 2>&1
fi

# DeepRescore2 normalize (needs PhosphoRS + AutoRT + pDeep candidate scores)
PHOS="$PACKAGE/native/phosphors/candidate_scores.tsv"
if [[ -s "$PHOS" && -s "$COMPONENTS/autort_candidate_scores.tsv" && -s "$COMPONENTS/pdeep3_candidate_scores.tsv" ]]; then
  "$PHOSLOC" $CODE/adapters/deeprescore2/normalize_deeprescore2.py \
    --dataset "$DS" \
    >"$LOGS/deeprescore2_normalize.log" 2>&1 || {
      echo "DEEPRESCRE2_NORMALIZE_FAIL $DS" >&2
      tail -40 "$LOGS/deeprescore2_normalize.log" >&2 || true
      exit 3
    }
fi

echo "DONE_COMPONENTS_$DS"
