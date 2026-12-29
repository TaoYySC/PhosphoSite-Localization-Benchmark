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
PACKAGE="$ROOT/results/PXD023665/benchmark_inputs/published_maxquant_candidates"
OUT="$ROOT/results/PXD023665/nine_tools"
INFERENCE="$OUT/inference"
LOGS="$OUT/logs"
STATE="$OUT/state"
COMMON_INPUT="$OUT/common_input"
ASCORE_SPECTRA_ROOT=${ASCORE_SPECTRA_ROOT:-$ROOT/results/PXD023665/ascorepro_spectra}
ASCORE_CONVERSION_WORKERS=${ASCORE_CONVERSION_WORKERS:-2}

PHOSLOC_PYTHON=${PHOSLOC_PYTHON:-python}
DEEPFLR_PYTHON=${DEEPFLR_PYTHON:-python}
AUTORT_PYTHON=${AUTORT_PYTHON:-python}
PDEEP_PYTHON=${PDEEP_PYTHON:-python}
DOTNET_BIN=${DOTNET_BIN:-dotnet}
CUDA_DEVICE=${CUDA_DEVICE:-0}

PHOSPHORS_EXE="$ROOT/data/PhosSight/tools/phosphors-mono/phosphoRS-mono.exe"
ASCORE_DLL="$ROOT/results/AScorePro/benchmark_patched/build/AScorePro.dll"
PTMPROPHET_BIN="$ROOT/results/PTMProphet/reproduction/build/PTMProphetParser"
DEEPFLR_CHECKPOINT="$ROOT/results/PXD000138/pretrained_localization_benchmark_v1/deepflr/checkpoint.pt"
DEEPFLR_UPSTREAM="$ROOT/tools/DeepFLR"
DEEPFLR_VOCAB="$DEEPFLR_UPSTREAM/phosT/phosT_vocab"
PHOSDETECT_CHECKPOINT="$ROOT/tools/PhosSight/PhosSight-DDA/Script/PhosDetect/model/best_model.pth"
AUTORT="$ROOT/tools/PhosSight/PhosSight-DDA/Script/AutoRT/autort.py"
AUTORT_MODEL="$ROOT/tools/PhosSight/PhosSight-DDA/Script/AutoRT/models/ptm_base_model/phosphorylation_sty/model.json"
PDEEP_RUN="$ROOT/tools/PhosSight/PhosSight-DDA/Script/pDeep3/Run/run.py"
PDEEP_ENTROPY="$ROOT/tools/PhosSight/PhosSight-DDA/Script/pDeep3/SpectralEntropy/program.py"
PDEEP_PACKAGE="$ROOT/tools/PhosSight/PhosSight-DDA/Script/pDeep3/pDeep3"
LUCIPHOR_JAR="$ROOT/tools/luciphor2/luciphor2_1.jar"
JAVA_IMAGE="eclipse-temurin@sha256:377fe8e36a4b1530d9d52020069367ef44313fa891a82ae102b1016a6a3a72f5"
MONO_IMAGE=${MONO_IMAGE:-mono:6.12.0.182}

mkdir -p "$OUT" "$INFERENCE" "$LOGS" "$STATE" "$COMMON_INPUT"
cd "$ROOT"
export PYTHONPATH="$CODE:$CODE/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

run_logged() {
  local log_file=$1
  shift
  printf 'COMMAND:' >>"$log_file"
  printf ' %q' "$@" >>"$log_file"
  printf '\n' >>"$log_file"
  "$@" 2>&1 | tee -a "$log_file"
}

run_once() {
  local marker=$1
  local log_file=$2
  shift 2
  if [[ -s "$marker" ]]; then
    printf 'Skipping completed step: %s\n' "$marker"
    return
  fi
  run_logged "$log_file" "$@"
  date --iso-8601=seconds >"$marker"
}

combine_tsv() {
  local output=$1
  shift
  if (( $# == 0 )); then
    printf 'No input TSV files found for aggregate: %s\n' "$output" >&2
    return 1
  fi
  local input
  for input in "$@"; do
    if [[ ! -s "$input" ]]; then
      printf 'Missing or empty input TSV for aggregate %s: %s\n' "$output" "$input" >&2
      return 1
    fi
  done
  local temporary
  temporary=$(mktemp "${output}.partial.XXXXXX")
  if ! awk 'FNR == 1 && NR != 1 {next} {print}' "$@" >"$temporary"; then
    rm -f -- "$temporary"
    return 1
  fi
  mv -- "$temporary" "$output"
}

preflight() {
  local required=(
    "$PACKAGE/common/psm_manifest.tsv"
    "$PACKAGE/common/candidate_manifest.tsv"
    "$PACKAGE/common/run_assets.tsv"
    "$PACKAGE/native/tool_input_status.tsv"
    "$ROOT/tools/ThermoRawFileParser/v1.4.5/ThermoRawFileParser.exe"
    "$PHOSPHORS_EXE" "$ASCORE_DLL" "$PTMPROPHET_BIN"
    "$DEEPFLR_CHECKPOINT" "$PHOSDETECT_CHECKPOINT"
    "$AUTORT_MODEL" "$LUCIPHOR_JAR"
    "$ROOT/tools/DeepDIA/data/models/charge2/epoch_035.hdf5"
    "$ROOT/tools/DeepDIA/data/models/charge3/epoch_034.hdf5"
  )
  local path
  for path in "${required[@]}"; do
    [[ -s "$path" ]] || { printf 'Missing required file: %s\n' "$path" >&2; return 1; }
  done
  [[ -x "$DOTNET_BIN" ]] || { printf 'DOTNET_BIN is not executable: %s\n' "$DOTNET_BIN" >&2; return 1; }
  command -v docker >/dev/null || { printf 'docker is required but was not found in PATH\n' >&2; return 1; }
  # Validate with DeepFLR's own NumPy 1.18 runtime.  Object arrays generated
  # by NumPy 2.x otherwise fail much later with a misleading numpy._core error.
  "$DEEPFLR_PYTHON" $CODE/pipelines/prepare_data/pxd023665/normalize_candidate_ion_ids.py \
    --package "$PACKAGE"
}

prepare_inference() {
  run_once "$STATE/00_inference_inputs.done" "$LOGS/00_inference_inputs.log" \
    "$PHOSLOC_PYTHON" $CODE/pipelines/prepare_data/pxd023665/prepare_nine_tool_inference.py \
    --package "$PACKAGE" --output-dir "$INFERENCE"
}

prepare_ascore_spectra() {
  mkdir -p "$ASCORE_SPECTRA_ROOT"
  run_logged "$LOGS/00_ascorepro_spectra.log" \
    "$PHOSLOC_PYTHON" $CODE/pipelines/prepare_data/pxd023665/prepare_ascore_spectra.py \
    --package "$PACKAGE" --output-dir "$ASCORE_SPECTRA_ROOT" \
    --workers "$ASCORE_CONVERSION_WORKERS"
  date --iso-8601=seconds >"$STATE/00_ascorepro_spectra.done"
}

run_phosphors() {
  local method="$OUT/01_phosphors"
  mkdir -p "$method"
  local run input run_out
  while IFS= read -r run; do
    input="$PACKAGE/native/phosphors/$run"
    run_out="$method/$run"
    mkdir -p "$run_out/raw" "$run_out/benchmark"
    if [[ ! -s "$run_out/benchmark/localization_summary.tsv" ]]; then
      run_logged "$LOGS/01_phosphors_${run}.log" \
        docker run --rm --user "$(id -u):$(id -g)" \
        -v "$ROOT:/work:ro" -v "$run_out:/output" \
        -w /work/data/PhosSight/tools/phosphors-mono "$MONO_IMAGE" \
        mono phosphoRS-mono.exe \
        -i "/work/results/PXD023665/benchmark_inputs/published_maxquant_candidates/native/phosphors/$run/input.xml" \
        -o /output/raw/phosphors.csv
      run_logged "$LOGS/01_phosphors_${run}.log" \
        "$PHOSLOC_PYTHON" -m adapters.phosphors.parse_output \
        --input-dir "$input" --output-csv "$run_out/raw/phosphors.csv" \
        --output-dir "$run_out/benchmark" \
        --parameter-set-id pxd023665_hcd_0.02da_noloss_explicitmods
    fi
  done < <(tail -n +2 "$PACKAGE/common/run_assets.tsv" | cut -f2)
  mapfile -t candidates < <(find "$method" -mindepth 3 -maxdepth 3 -path '*/benchmark/candidate_scores.tsv' | sort)
  mapfile -t summaries < <(find "$method" -mindepth 3 -maxdepth 3 -path '*/benchmark/localization_summary.tsv' | sort)
  mapfile -t coverage < <(find "$method" -mindepth 3 -maxdepth 3 -path '*/benchmark/coverage.tsv' | sort)
  combine_tsv "$method/candidate_scores.tsv" "${candidates[@]}"
  combine_tsv "$method/localization_summary.tsv" "${summaries[@]}"
  combine_tsv "$method/coverage.tsv" "${coverage[@]}"
  date --iso-8601=seconds >"$STATE/01_phosphors.done"
}

run_ascorepro() {
  local method="$OUT/02_ascorepro"
  mkdir -p "$method"
  local run input run_out options scans reference_mzml preflight_report
  while IFS= read -r run; do
    input="$PACKAGE/native/ascorepro/$run"
    run_out="$method/$run"
    options="$run_out/input/options.json"
    scans="$ASCORE_SPECTRA_ROOT/$run/$run.ascorepro.mzML"
    reference_mzml="$ROOT/results/PXD023665/preprocessing/spectra/$run/$run.indexed.mzML"
    preflight_report="$run_out/input/mzml_preflight.json"
    mkdir -p "$run_out/input" "$run_out/raw" "$run_out/benchmark"
    if [[ ! -s "$run_out/benchmark/localization_summary.tsv" ]]; then
      run_logged "$LOGS/02_ascorepro_${run}.log" \
        "$PHOSLOC_PYTHON" $CODE/pipelines/prepare_data/pxd023665/validate_ascore_mzml.py \
        --mzml "$scans" --peptides "$input/peptides.tsv" \
        --reference-mzml "$reference_mzml" \
        --report "$preflight_report"
      run_logged "$LOGS/02_ascorepro_${run}.log" \
        "$PHOSLOC_PYTHON" $CODE/pipelines/prepare_data/pxd023665/prepare_ascore_runtime.py \
        --source "$input/options.json" --output "$options" --raw-dir "$run_out/raw" \
        --scans "$scans"
      run_logged "$LOGS/02_ascorepro_${run}.log" \
        "$DOTNET_BIN" "$ASCORE_DLL" -j "$options"
      run_logged "$LOGS/02_ascorepro_${run}.log" \
        "$PHOSLOC_PYTHON" -m adapters.ascorepro.parse_patched_output \
        --input-dir "$input" --top-output "$run_out/raw/top_summary.tsv" \
        --candidate-output "$run_out/raw/candidate_scores.tsv" \
        --error-output "$run_out/raw/errors.tsv" --output-dir "$run_out/benchmark" \
        --parameter-set-id pxd023665_mob_explicitmods_benchmark_v1
    fi
  done < <(tail -n +2 "$PACKAGE/common/run_assets.tsv" | cut -f2)
  local table
  for table in candidates localization_summary coverage tool_errors; do
    mapfile -t files < <(find "$method" -mindepth 3 -maxdepth 3 -path "*/benchmark/$table.tsv" | sort)
    combine_tsv "$method/$table.tsv" "${files[@]}"
  done
  date --iso-8601=seconds >"$STATE/02_ascorepro.done"
}

run_ptmprophet() {
  local method="$OUT/03_ptmprophet"
  mkdir -p "$method"
  local run input run_out pepxml output
  while IFS= read -r run; do
    input="$PACKAGE/native/ptmprophet/$run"
    pepxml="$input/$run.benchmark.pepXML"
    run_out="$method/$run"
    output="$run_out/raw/output.mod.pepXML"
    mkdir -p "$run_out/raw" "$run_out/benchmark"
    if [[ ! -s "$run_out/benchmark/localization_summary.tsv" ]]; then
      run_logged "$LOGS/03_ptmprophet_${run}.log" \
        "$PTMPROPHET_BIN" MINPROB=0 KEEPOLD EM=2 MAXTHREADS=4 \
        STY:79.966331:-97.976896 "$pepxml" "$output"
      run_logged "$LOGS/03_ptmprophet_${run}.log" \
        "$PHOSLOC_PYTHON" -m adapters.ptmprophet.parse_output \
        --input-dir "$input" --output-pepxml "$output" \
        --output-dir "$run_out/benchmark" \
        --parameter-set-id pxd023665_em2_explicit_phospho_v1 \
        --ptm-name STY:79.966331:-97.976896
    fi
  done < <(tail -n +2 "$PACKAGE/common/run_assets.tsv" | cut -f2)
  local table
  for table in site_probabilities localization_summary coverage; do
    mapfile -t files < <(find "$method" -mindepth 3 -maxdepth 3 -path "*/benchmark/$table.tsv" | sort)
    combine_tsv "$method/$table.tsv" "${files[@]}"
  done
  date --iso-8601=seconds >"$STATE/03_ptmprophet.done"
}

run_deepflr() {
  local method="$OUT/04_deepflr"
  mkdir -p "$method"
  if [[ ! -s "$method/localization_summary.tsv" ]]; then
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" run_logged "$LOGS/04_deepflr.log" \
      "$DEEPFLR_PYTHON" -m adapters.deepflr.benchmark evaluate \
      --checkpoint "$DEEPFLR_CHECKPOINT" --upstream "$DEEPFLR_UPSTREAM" \
      --vocab "$DEEPFLR_VOCAB" --candidate-manifest "$INFERENCE/candidate_manifest.tsv" \
      --benchmark-psm "$INFERENCE/benchmark_psm.tsv" \
      --split-manifest "$INFERENCE/split_manifest.tsv" --package "$PACKAGE" \
      --output-dir "$method" --split all --device cuda --batch-size 512
  fi
  date --iso-8601=seconds >"$STATE/04_deepflr.done"
}

run_prosit_ptm() {
  local method="$OUT/05_prosit_ptm"
  mkdir -p "$method/cache"
  if [[ ! -s "$method/localization_summary.tsv" ]]; then
    run_logged "$LOGS/05_prosit_ptm.log" \
      "$PHOSLOC_PYTHON" -m adapters.prosit_ptm.pretrained_koina \
      --candidate-manifest "$INFERENCE/candidate_manifest.tsv" \
      --benchmark-psm "$INFERENCE/benchmark_psm.tsv" --package "$PACKAGE" \
      --output-dir "$method" --cache-dir "$method/cache" --split all \
      --primary-score intensity --strict-zero-shot --batch-size 500 \
      --checkpoint-every 5 --timeout 180 --retries 5
  fi
  date --iso-8601=seconds >"$STATE/05_prosit_ptm.done"
}

run_phossight() {
  local method="$OUT/06_phossight"
  local components="$method/components"
  local detect="$method/phosdetect"
  local fusion="$method/localization"
  mkdir -p "$components" "$detect" "$fusion"
  if [[ ! -s "$detect/localization_summary.tsv" ]]; then
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" run_logged "$LOGS/06_phosdetect.log" \
      "$DEEPFLR_PYTHON" -m adapters.phossight.benchmark evaluate \
      --checkpoint "$PHOSDETECT_CHECKPOINT" \
      --candidate-manifest "$INFERENCE/phossight_candidate_manifest.tsv" \
      --benchmark-psm "$INFERENCE/benchmark_psm.tsv" --output-dir "$detect" \
      --split all --device cuda --batch-size 4096 --official-pretrained --max-length 53
  fi
  if [[ ! -s "$components/preparation_metadata.json" ]]; then
    run_logged "$LOGS/06_phossight_prepare.log" \
      "$PHOSLOC_PYTHON" -m adapters.phossight.pretrained_workflow prepare \
      --candidate-manifest "$INFERENCE/candidate_manifest.tsv" \
      --benchmark-psm "$INFERENCE/benchmark_psm.tsv" \
      --run-assets "$PACKAGE/common/run_assets.tsv" --output-dir "$components" --split all
  fi
  if [[ ! -s "$components/autort_output/fullcohort.tsv" ]]; then
    mkdir -p "$components/autort_output"
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" run_logged "$LOGS/06_autort.log" \
      "$AUTORT_PYTHON" "$AUTORT" predict -t "$components/autort_input.tsv" \
      -s "$AUTORT_MODEL" -o "$components/autort_output" -p fullcohort
  fi
  if [[ ! -s "$components/autort_candidate_scores.tsv" ]]; then
    run_logged "$LOGS/06_autort_collect.log" \
      "$PHOSLOC_PYTHON" -m adapters.phossight.pretrained_workflow collect-autort \
      --candidate-inputs "$components/candidate_inputs.tsv" \
      --predictions "$components/autort_output/fullcohort.tsv" \
      --output "$components/autort_candidate_scores.tsv"
  fi
  export PYTHONPATH="$PDEEP_PACKAGE:$CODE:$CODE/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
  if [[ ! -s "$components/pdeep3_predictions.txt" ]]; then
    CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" run_logged "$LOGS/06_pdeep3_predict.log" \
      "$PDEEP_PYTHON" "$PDEEP_RUN" "$components/pdeep3_zero_shot.cfg" \
      "$components/pdeep3_predictions.txt"
  fi
  if [[ ! -s "$components/pdeep3_entropy.tsv" ]]; then
    run_logged "$LOGS/06_pdeep3_entropy.log" \
      "$PDEEP_PYTHON" "$PDEEP_ENTROPY" "$components/pdeep3_input.tsv" \
      "$components/all_observed.mgf" "$components/pdeep3_predictions.txt" \
      "$components/pdeep3_entropy.tsv"
  fi
  if [[ ! -s "$components/pdeep3_candidate_scores.tsv" ]]; then
    run_logged "$LOGS/06_pdeep3_collect.log" \
      "$PHOSLOC_PYTHON" -m adapters.phossight.pretrained_workflow collect-pdeep \
      --candidate-inputs "$components/candidate_inputs.tsv" \
      --entropy-results "$components/pdeep3_entropy.tsv" \
      --output "$components/pdeep3_candidate_scores.tsv"
  fi
  if [[ ! -s "$fusion/localization_summary.tsv" ]]; then
    run_logged "$LOGS/06_phossight_fusion.log" \
      "$PHOSLOC_PYTHON" -m adapters.phossight.fuse_candidates \
      --phosphors-candidates "$OUT/01_phosphors/candidate_scores.tsv" \
      --phosdetect-candidates "$detect/candidate_scores.tsv" \
      --autort-candidates "$components/autort_candidate_scores.tsv" \
      --pdeep-candidates "$components/pdeep3_candidate_scores.tsv" \
      --benchmark-psm "$INFERENCE/benchmark_psm.tsv" \
      --output-dir "$fusion" --split all
  fi
  date --iso-8601=seconds >"$STATE/06_phossight.done"
}

run_luciphor2() {
  local method="$OUT/LuciPHOr2/PXD023665/full"
  if [[ ! -s "$method/luciphor_results.tsv" ]]; then
    run_logged "$LOGS/07_luciphor_prepare.log" \
      "$PHOSLOC_PYTHON" $CODE/adapters/luciphor/prepare_common_and_luciphor.py \
      --dataset PXD023665 --variant full --output-root "$OUT" --common-root "$COMMON_INPUT"
    run_logged "$LOGS/07_luciphor_run.log" \
      docker run --rm --user "$(id -u):$(id -g)" --memory=24g -v "$ROOT:$ROOT" -w "$ROOT" "$JAVA_IMAGE" \
      java -Xmx20g -jar "$LUCIPHOR_JAR" "$method/luciphor2.cfg"
  fi
  if [[ ! -s "$method/standardized_predictions.tsv" ]]; then
    run_logged "$LOGS/07_luciphor_normalize.log" \
      "$PHOSLOC_PYTHON" $CODE/adapters/luciphor/normalize_luciphor.py \
      --dataset PXD023665 --variant full --output-root "$OUT"
  fi
  date --iso-8601=seconds >"$STATE/07_luciphor2.done"
}

run_deepms2() {
  local method="$OUT/DeepMS2-phospho/PXD023665/full"
  if [[ ! -s "$method/PXD023665.full.psm.csv" ]]; then
    run_logged "$LOGS/08_deepms2_prepare.log" \
      "$PHOSLOC_PYTHON" $CODE/adapters/deepms2/prepare_deepms2.py \
      --dataset PXD023665 --variant full --output-root "$OUT" --common-root "$COMMON_INPUT"
  fi
  if [[ ! -s "$method/spectral_matching_result.csv" ]]; then
    run_logged "$LOGS/08_deepms2_run.log" \
      "$PHOSLOC_PYTHON" $CODE/adapters/deepms2/run_deepms2.py \
      --dataset PXD023665 --variant full --output-root "$OUT" --log-dir "$LOGS"
  fi
  if [[ ! -s "$method/standardized_predictions.tsv" ]]; then
    run_logged "$LOGS/08_deepms2_normalize.log" \
      "$PHOSLOC_PYTHON" $CODE/adapters/deepms2/normalize_deepms2.py \
      --dataset PXD023665 --variant full --output-root "$OUT" --common-root "$COMMON_INPUT"
  fi
  date --iso-8601=seconds >"$STATE/08_deepms2.done"
}

run_deeprescore2() {
  local method="$OUT/DeepRescore2_frozen_pretrained/PXD023665/full"
  if [[ ! -s "$method/standardized_predictions.tsv" ]]; then
    run_logged "$LOGS/09_deeprescore2.log" \
      "$PHOSLOC_PYTHON" $CODE/adapters/deeprescore2/normalize_deeprescore2.py \
      --dataset PXD023665 --output-root "$OUT" \
      --benchmark-psm "$INFERENCE/benchmark_psm.tsv" \
      --phosphors-candidates "$OUT/01_phosphors/candidate_scores.tsv" \
      --autort-candidates "$OUT/06_phossight/components/autort_candidate_scores.tsv" \
      --pdeep-candidates "$OUT/06_phossight/components/pdeep3_candidate_scores.tsv"
  fi
  date --iso-8601=seconds >"$STATE/09_deeprescore2.done"
}

finalize() {
  find "$OUT" -type f ! -name checksums.sha256 -print0 \
    | sort -z | xargs -0 sha256sum >"$OUT/checksums.sha256"
  date --iso-8601=seconds >"$STATE/10_complete.done"
  printf 'Nine-tool PXD023665 outputs: %s\n' "$OUT"
}

main() {
  preflight
  prepare_inference
  prepare_ascore_spectra
  run_phosphors
  run_ascorepro
  run_ptmprophet
  run_deepflr
  run_prosit_ptm
  run_phossight
  run_luciphor2
  run_deepms2
  run_deeprescore2
  finalize
}

main "$@"
