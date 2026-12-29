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
# Orchestrate Phase 0–6 for one synthetic DDA accession.
# Non-pass Phase1 → no-op (no convert/search/package).
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
PXD="${1:?usage: run_dataset.sh <PXD> [--smoke] [--skip-msfragger] [--skip-andromeda]}"
shift || true
PYTHON="${PHOSLOC_PYTHON:-python}"
SMOKE=0
SKIP_MSF=0
SKIP_AND=0
ALLOW_PHASE1_FREEZE=0
for arg in "$@"; do
  case "$arg" in
    --smoke) SMOKE=1; ALLOW_PHASE1_FREEZE=1 ;;
    --skip-msfragger) SKIP_MSF=1; ALLOW_PHASE1_FREEZE=1 ;;
    --skip-andromeda) SKIP_AND=1 ;;
    --allow-phase1-subset-freeze) ALLOW_PHASE1_FREEZE=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
mkdir -p "$ROOT/results/$PXD/preprocess" "$ROOT/results/synthetic_dda_preprocess"
"$PYTHON" "$CODE/scripts/stage_synthetic_references.py" --stage --dest "$ROOT" >/dev/null

echo "=== Phase 0/1: acquisition + truth/scan gate ($PXD) ==="
set +e
"$PYTHON" -m pipelines.prepare_data.synthetic_dda.gate_phase1 "$PXD"
GATE_RC=$?
set -e
GATE="$ROOT/results/$PXD/preprocess/phase1_gate.json"
decision="$("$PYTHON" - <<PY
import json
from pathlib import Path
print(json.loads(Path("$GATE").read_text()).get("decision","hold"))
PY
)"
if [[ "$decision" != "pass" ]]; then
  echo "HOLD: $PXD phase1=$decision — skip Phase 2–6"
  "$PYTHON" -m pipelines.prepare_data.synthetic_dda.update_status
  exit 0
fi

echo "=== Phase 2: spectrum conversion ==="
bash "$ROOT/$CODE/pipelines/prepare_data/synthetic_dda/convert_spectra.sh" "$PXD"

if [[ "$SKIP_MSF" -eq 0 ]]; then
  echo "=== Phase 3: MSFragger + Percolator ==="
  bash "$ROOT/$CODE/pipelines/prepare_data/synthetic_dda/run_msfragger.sh" "$PXD"
fi

echo "=== Phase 4: freeze single-phospho STY≥2 cohort ==="
if [[ "$ALLOW_PHASE1_FREEZE" -eq 1 ]]; then
  # Prefer MSFragger table when present; else Phase1 subset smoke freeze.
  MSF_TSV="$ROOT/results/$PXD/formal/unified_search/normalized/msfragger_psm_qvalue_lt_0.01.tsv"
  if [[ -s "$MSF_TSV" ]]; then
    "$PYTHON" -m pipelines.prepare_data.synthetic_dda.freeze_cohort "$PXD" --msfragger-psm "$MSF_TSV"
  else
    "$PYTHON" -m pipelines.prepare_data.synthetic_dda.freeze_cohort "$PXD" --allow-phase1-subset-freeze
  fi
else
  "$PYTHON" -m pipelines.prepare_data.synthetic_dda.freeze_cohort "$PXD"
fi

echo "=== Phase 5: common package + materialize (no prosit) ==="
if [[ "$SMOKE" -eq 1 ]]; then
  export SKIP_CANDIDATE_IONS=1
  export SKIP_MATERIALIZE=1
fi
bash "$ROOT/$CODE/pipelines/prepare_data/synthetic_dda/prepare_package.sh" "$PXD"

if [[ "$SKIP_AND" -eq 0 ]]; then
  echo "=== Phase 6: Andromeda PTM-SCORE smoke ==="
  LIMIT_ARGS=()
  if [[ "$SMOKE" -eq 1 ]]; then
    LIMIT_ARGS=(--limit 20)
  fi
  OUT="$ROOT/results/Andromeda/$PXD/smoke_v1"
  ASSEMBLY="${ANDROMEDA_ASSEMBLY:-$ROOT/results/Andromeda/builds/legacy_benchmark_v2/bin/Localize.dll}"
  DOTNET_BIN="${DOTNET_BIN:-dotnet}"
  if [[ ! -s "$ASSEMBLY" ]]; then
    "$PYTHON" -m adapters.andromeda.build --output-dir "$(dirname "$(dirname "$ASSEMBLY")")" --dotnet "$DOTNET_BIN"
  fi
  mkdir -p "$(dirname "$OUT")"
  # Let the adapter create $OUT; capture logs beside it after success/failure.
  set +e
  "$PYTHON" -m adapters.andromeda.benchmark \
    --dataset "$PXD" \
    --benchmark-psm "$ROOT/results/$PXD/dl_benchmark_v1/benchmark_psm.tsv" \
    --package "$ROOT/results/$PXD/benchmark_inputs/msfragger_primary" \
    --output-dir "$OUT" \
    --dotnet "$DOTNET_BIN" \
    --assembly "$ASSEMBLY" \
    --workers "${ANDROMEDA_WORKERS:-4}" \
    --resume \
    "${LIMIT_ARGS[@]}" \
    >"$ROOT/results/$PXD/preprocess/andromeda_smoke.log" 2>&1
  AND_RC=$?
  set -e
  mkdir -p "$OUT/logs"
  cp -f "$ROOT/results/$PXD/preprocess/andromeda_smoke.log" "$OUT/logs/workflow.log" 2>/dev/null || true
  if [[ "$AND_RC" -ne 0 ]]; then
    echo "WARN: Andromeda smoke returned $AND_RC; see $OUT/logs/workflow.log" >&2
  fi
fi

"$PYTHON" -m pipelines.prepare_data.synthetic_dda.update_status
echo "DONE $PXD decision=pass"
