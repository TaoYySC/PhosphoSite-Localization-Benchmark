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
# Convert the 96 PXD000138 RAW files to MGF, mzML, indexed mzML, and metadata.
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
RAW_DIR="$ROOT/data/PXD000138"
SPECTRA_ROOT="$ROOT/results/PXD000138/formal/spectra"
PARSER_DIR="$ROOT/tools/ThermoRawFileParser/v1.4.5"
IMAGE="${THERMORAW_IMAGE:-mono:6.12.0.182}"
CONVERT_JOBS="${CONVERT_JOBS:-1}"

cd "$ROOT"

convert_one() {
  local run_id="$1"
  local raw="$RAW_DIR/${run_id}.raw"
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

  if [[ ! -s "$mgf" || ! -s "$metadata" ]]; then
    docker run --rm \
      -u "$(id -u):$(id -g)" \
      -v "$ROOT:/work" \
      -v "$PARSER_DIR:/app:ro" \
      -w /app \
      "$IMAGE" \
      mono ThermoRawFileParser.exe \
      -i "/work/data/PXD000138/${run_id}.raw" \
      -b "/work/results/PXD000138/formal/spectra/${run_id}/${run_id}.mgf" \
      -f 0 -L 2 -P -m 1 \
      -c "/work/results/PXD000138/formal/spectra/${run_id}/${run_id}-metadata.txt"
  fi
  if [[ ! -s "$mzml" ]]; then
    docker run --rm \
      -u "$(id -u):$(id -g)" \
      -v "$ROOT:/work" \
      -v "$PARSER_DIR:/app:ro" \
      -w /app \
      "$IMAGE" \
      mono ThermoRawFileParser.exe \
      -i "/work/data/PXD000138/${run_id}.raw" \
      -b "/work/results/PXD000138/formal/spectra/${run_id}/${run_id}.mzML" \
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
      -i "/work/data/PXD000138/${run_id}.raw" \
      -b "/work/results/PXD000138/formal/spectra/${run_id}/${run_id}.indexed.mzML" \
      -f 2 -m 2
  fi
  test -s "$mgf"
  test -s "$mzml"
  test -s "$indexed"
  test -s "$metadata"
  printf '%s\tready\t%s\n' "$run_id" "$output"
}
export -f convert_one
export ROOT RAW_DIR SPECTRA_ROOT PARSER_DIR IMAGE

if [[ "$CONVERT_JOBS" -le 1 ]]; then
  for run_id in $(seq 1 96); do
    convert_one "$run_id"
  done
else
  seq 1 96 | xargs -P "$CONVERT_JOBS" -n 1 bash -c 'convert_one "$1"' _
fi
