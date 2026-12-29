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
# Phase 5: common package + optional materialize (no prositptm).
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
PXD="${1:?usage: prepare_package.sh <PXD>}"
PYTHON="${PHOSLOC_PYTHON:-python}"
PACKAGE="$ROOT/results/$PXD/benchmark_inputs/msfragger_primary"
GATE="$ROOT/results/$PXD/preprocess/phase1_gate.json"
METHODS="${MATERIALIZE_METHODS:-phosphors,ascorepro,ptmprophet,deepflr,phossight}"

cd "$ROOT"
decision="$("$PYTHON" - <<PY
import json
from pathlib import Path
p=Path("$GATE")
print(json.loads(p.read_text()).get("decision","hold") if p.is_file() else "hold")
PY
)"
if [[ "$decision" != "pass" ]]; then
  echo "HOLD: skip package for $PXD" >&2
  exit 0
fi

"$PYTHON" -m pipelines.prepare_data.synthetic_dda.prepare_package "$PXD"

if [[ "${SKIP_CANDIDATE_IONS:-0}" != "1" ]]; then
  "$PYTHON" -m pipelines.prepare_data.benchmark_inputs.build_candidate_ions --package "$PACKAGE" \
    || echo "WARN: build_candidate_ions failed; continuing" >&2
fi

if [[ "${SKIP_MATERIALIZE:-0}" != "1" ]]; then
  "$PYTHON" -m pipelines.prepare_data.benchmark_inputs.materialize_tool_inputs \
    --package "$PACKAGE" \
    --methods "$METHODS" \
    || echo "WARN: materialize_tool_inputs failed; package manifests still written" >&2
fi

if [[ "${SKIP_EXTENDED_METHODS:-0}" != "1" ]]; then
  "$PYTHON" -m pipelines.prepare_data.synthetic_dda.prepare_extended_methods "$PXD" \
    || echo "WARN: prepare_extended_methods failed" >&2
fi

echo "package ready: $PACKAGE (methods=$METHODS; no prositptm)"
