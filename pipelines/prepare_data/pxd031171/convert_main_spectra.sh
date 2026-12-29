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
RAW_DIR="$ROOT/data/PXD031171/data/PXD031171"
MANIFEST="$ROOT/data/PXD031171/PXD031171-raw-manifest.tsv"
SPECTRA_ROOT="$ROOT/results/PXD031171/formal/spectra"
PARSER_DIR="$ROOT/tools/ThermoRawFileParser/v1.4.5"
IMAGE="mono:6.12.0.182"
RUNS=(ea06331 ea06335 ea06339)

cd "$ROOT"
for run_id in "${RUNS[@]}"; do
  raw="$RAW_DIR/$run_id.raw"
  expected="$(awk -F '\t' -v file="$run_id.raw" '$1 == file {print $3}' "$MANIFEST")"
  if [[ ! -s "$raw" ]]; then
    printf '%s\tblocked_missing_raw\t%s\n' "$run_id" "$raw" >&2
    exit 2
  fi
  actual="$(stat -c '%s' "$raw")"
  if [[ "$actual" != "$expected" ]]; then
    printf '%s\traw_size_mismatch\texpected=%s\tactual=%s\n' \
      "$run_id" "$expected" "$actual" >&2
    exit 2
  fi

  output="$SPECTRA_ROOT/$run_id"
  mkdir -p "$output"
  mgf="$output/$run_id.mgf"
  mzml="$output/$run_id.mzML"
  indexed="$output/$run_id.indexed.mzML"
  metadata="$output/$run_id-metadata.txt"

  if [[ ! -s "$mgf" || ! -s "$metadata" ]]; then
    docker run --rm \
      -u "$(id -u):$(id -g)" \
      -v "$ROOT:/work" \
      -v "$PARSER_DIR:/app:ro" \
      -w /app \
      "$IMAGE" \
      mono ThermoRawFileParser.exe \
      -i "/work/${raw#"$ROOT/"}" \
      -b "/work/${mgf#"$ROOT/"}" \
      -f 0 -L 2 -P -m 1 \
      -c "/work/${metadata#"$ROOT/"}"
  fi

  if [[ ! -s "$mzml" ]]; then
    docker run --rm \
      -u "$(id -u):$(id -g)" \
      -v "$ROOT:/work" \
      -v "$PARSER_DIR:/app:ro" \
      -w /app \
      "$IMAGE" \
      mono ThermoRawFileParser.exe \
      -i "/work/${raw#"$ROOT/"}" \
      -b "/work/${mzml#"$ROOT/"}" \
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
      -i "/work/${raw#"$ROOT/"}" \
      -b "/work/${indexed#"$ROOT/"}" \
      -f 2 -m 2
  fi

  test -s "$mgf"
  test -s "$mzml"
  test -s "$indexed"
  test -s "$metadata"
  printf '%s\tready\t%s\n' "$run_id" "$output"
done

python -m pipelines.prepare_data.pxd031171.preprocess assets
