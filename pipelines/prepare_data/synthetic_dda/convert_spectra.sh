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
# Phase 2: ThermoRawFileParser → mgf [/ mzML / indexed.mzML] for one PXD.
#
# Env knobs:
#   CONVERT_FORMATS=mgf|all     (default: all). "mgf" skips mzML/indexed for speed.
#   CONVERT_JOBS=N              parallel run conversions (default: 1).
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
PXD="${1:?usage: convert_spectra.sh <PXD>}"
PYTHON="${PHOSLOC_PYTHON:-python}"
PARSER_DIR="$ROOT/tools/ThermoRawFileParser/v1.4.5"
IMAGE="${THERMORAW_IMAGE:-mono:6.12.0.182}"
SPECTRA_ROOT="$ROOT/results/$PXD/formal/spectra"
GATE="$ROOT/results/$PXD/preprocess/phase1_gate.json"
CONVERT_FORMATS="${CONVERT_FORMATS:-all}"
CONVERT_JOBS="${CONVERT_JOBS:-1}"

cd "$ROOT"
if [[ ! -s "$GATE" ]]; then
  "$PYTHON" -m pipelines.prepare_data.synthetic_dda.gate_phase1 "$PXD" || true
fi

decision="$("$PYTHON" -c "import json; from pathlib import Path; print(json.loads(Path(r'$GATE').read_text()).get('decision','hold'))")"
if [[ "$decision" != "pass" ]]; then
  echo "HOLD: Phase1 decision=$decision - skip spectrum conversion for $PXD" >&2
  exit 0
fi

mapfile -t RUNS < <(ROOT="$ROOT" PXD="$PXD" "$PYTHON" - <<'PY'
import os
from pathlib import Path
from pipelines.prepare_data.synthetic_dda.config import load_dataset, resolve_path
cfg = load_dataset(os.environ["PXD"], root=Path(os.environ["ROOT"]))
for run in cfg.get("runs") or []:
    raw = resolve_path(cfg, run["raw_path"])
    print(f"{run['run_id']}\t{raw}")
PY
)

convert_one() {
  local line="$1"
  local run_id="${line%%$'\t'*}"
  local raw="${line#*$'\t'}"
  if [[ ! -s "$raw" ]]; then
    echo "missing raw: $raw" >&2
    return 2
  fi
  local output="$SPECTRA_ROOT/$run_id"
  mkdir -p "$output"
  local mgf="$output/$run_id.mgf"
  local mzml="$output/$run_id.mzML"
  local indexed="$output/$run_id.indexed.mzML"
  local metadata="$output/$run_id-metadata.txt"
  local rel_raw="${raw#"$ROOT/"}"
  local rel_mgf="${mgf#"$ROOT/"}"
  local rel_mzml="${mzml#"$ROOT/"}"
  local rel_indexed="${indexed#"$ROOT/"}"
  local rel_meta="${metadata#"$ROOT/"}"

  if [[ ! -s "$mgf" || ! -s "$metadata" ]]; then
    docker run --rm \
      -u "$(id -u):$(id -g)" \
      -v "$ROOT:/work" \
      -v "$PARSER_DIR:/app:ro" \
      -w /app \
      "$IMAGE" \
      mono ThermoRawFileParser.exe \
      -i "/work/$rel_raw" \
      -b "/work/$rel_mgf" \
      -f 0 -L 2 -P -m 1 \
      -c "/work/$rel_meta"
  fi
  if [[ "$CONVERT_FORMATS" != "mgf" ]]; then
    if [[ ! -s "$mzml" ]]; then
      docker run --rm \
        -u "$(id -u):$(id -g)" \
        -v "$ROOT:/work" \
        -v "$PARSER_DIR:/app:ro" \
        -w /app \
        "$IMAGE" \
        mono ThermoRawFileParser.exe \
        -i "/work/$rel_raw" \
        -b "/work/$rel_mzml" \
        -f 1 -m 2
    fi
    if [[ ! -s "$indexed" ]]; then
      docker run --rm \
        -u "$(id -u):$(id -g)" \
        -v "$ROOT:/work" \
        -v "$PARSER_DIR:/app:ro" \
        -w /app \
        "$IMAGE" \
        mono ThermoRawFileParser.exe \
        -i "/work/$rel_raw" \
        -b "/work/$rel_indexed" \
        -f 2 -m 2
    fi
    if [[ ! -s "$mgf" || ! -s "$mzml" || ! -s "$indexed" || ! -s "$metadata" ]]; then
      echo "convert incomplete for $run_id (need mgf+mzML+indexed+metadata)" >&2
      return 3
    fi
  else
    if [[ ! -s "$mgf" || ! -s "$metadata" ]]; then
      echo "convert incomplete for $run_id (need mgf+metadata)" >&2
      return 3
    fi
  fi
  printf '%s\tready\t%s\n' "$run_id" "$output"
}
export -f convert_one
export ROOT PARSER_DIR IMAGE SPECTRA_ROOT CONVERT_FORMATS

echo "convert $PXD formats=$CONVERT_FORMATS jobs=$CONVERT_JOBS runs=${#RUNS[@]}"
if [[ "$CONVERT_JOBS" -le 1 ]]; then
  for line in "${RUNS[@]}"; do
    convert_one "$line"
  done
else
  printf '%s\n' "${RUNS[@]}" | xargs -d '\n' -P "$CONVERT_JOBS" -n 1 bash -c 'convert_one "$1"' _
fi
