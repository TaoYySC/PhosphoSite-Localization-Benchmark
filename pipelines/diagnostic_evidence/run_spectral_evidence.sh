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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$DATA"
PYTHON_BIN="${PHOSLOC_PYTHON:-python}"
PIPELINE="$SCRIPT_DIR/run_spectral_evidence.py"
MODE=""
TOLERANCE_DA="0.02"
PILOT_PER_STRATUM="8"
TIE_EPSILON="1e-12"

usage() {
  cat <<'EOF'
Usage: run_spectral_evidence.sh --mode {pilot|full} [options]

Required:
  --mode pilot|full       Pilot selects a deterministic acquisition/configuration subset.
                          Full processes both complete Common Valid Cohorts.

Options:
  --tolerance-da VALUE    Closed fragment matching tolerance in Da (default: 0.02).
  --pilot-per-stratum N   Pilot PSMs per dataset/charge/mode/phosphate stratum (default: 8).
  --tie-epsilon VALUE     Evidence-score tie threshold (default: 1e-12).
  --help                  Show this help message.

Pilot and full outputs are isolated under:
  results/shared_failure_analysis/04_spectral_evidence/{pilot,full}/

The script does not install software, download data, convert spectra, run models,
or automatically start full mode after pilot mode.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { printf 'ERROR: --mode requires a value\n' >&2; exit 2; }
      MODE="$2"; shift 2 ;;
    --tolerance-da)
      [[ $# -ge 2 ]] || { printf 'ERROR: --tolerance-da requires a value\n' >&2; exit 2; }
      TOLERANCE_DA="$2"; shift 2 ;;
    --pilot-per-stratum)
      [[ $# -ge 2 ]] || { printf 'ERROR: --pilot-per-stratum requires a value\n' >&2; exit 2; }
      PILOT_PER_STRATUM="$2"; shift 2 ;;
    --tie-epsilon)
      [[ $# -ge 2 ]] || { printf 'ERROR: --tie-epsilon requires a value\n' >&2; exit 2; }
      TIE_EPSILON="$2"; shift 2 ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      printf 'ERROR: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  printf 'ERROR: explicitly choose --mode pilot or --mode full\n' >&2
  usage >&2
  exit 2
fi

REQUIRED_INPUTS=(
  "$PROJECT_ROOT/results/shared_failure_analysis/01_shared_errors/nine_method_psm_correctness.tsv"
  "$PROJECT_ROOT/results/shared_failure_analysis/03_theoretical_features/theoretical_psm_features.tsv"
  "$PROJECT_ROOT/results/shared_failure_analysis/03_theoretical_features/theoretical_isomers.tsv.gz"
  "$PROJECT_ROOT/results/shared_failure_analysis/03_theoretical_features/theoretical_sdi_pairs.tsv.gz"
  "$PROJECT_ROOT/results/shared_failure_analysis/03_theoretical_features/theoretical_site_determining_ions.tsv.gz"
  "$PIPELINE"
  "$PYTHON_BIN"
)
for required in "${REQUIRED_INPUTS[@]}"; do
  if [[ ! -s "$required" ]]; then
    printf 'ERROR: required input is missing or empty: %s\n' "$required" >&2
    exit 2
  fi
done

for dataset in PXD000138 PXD031171; do
  spectra_root="$PROJECT_ROOT/results/$dataset/formal/spectra"
  if [[ ! -d "$spectra_root" ]]; then
    printf 'ERROR: authoritative spectra directory is missing: %s\n' "$spectra_root" >&2
    exit 2
  fi
done

OUTPUT_DIR="$PROJECT_ROOT/results/shared_failure_analysis/04_spectral_evidence/$MODE"
LOG_DIR="$PROJECT_ROOT/logs/shared_failure_analysis/04_spectral_evidence"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
TIMESTAMP="$(date -u +'%Y%m%dT%H%M%SZ')"
LOG_PATH="$LOG_DIR/${MODE}_${TIMESTAMP}.log"

printf 'Stage 4 spectral evidence extraction\n'
printf '  mode: %s\n' "$MODE"
printf '  project root: %s\n' "$PROJECT_ROOT"
printf '  output: %s\n' "$OUTPUT_DIR"
printf '  log: %s\n' "$LOG_PATH"
printf '  tolerance: %s Da\n' "$TOLERANCE_DA"

"$PYTHON_BIN" "$PIPELINE" \
  --project-root "$PROJECT_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --mode "$MODE" \
  --tolerance-da "$TOLERANCE_DA" \
  --pilot-per-stratum "$PILOT_PER_STRATUM" \
  --tie-epsilon "$TIE_EPSILON" \
  2>&1 | tee "$LOG_PATH"

printf 'Stage 4 %s run finished successfully.\n' "$MODE"
printf 'Results: %s\n' "$OUTPUT_DIR"
printf 'Log: %s\n' "$LOG_PATH"
