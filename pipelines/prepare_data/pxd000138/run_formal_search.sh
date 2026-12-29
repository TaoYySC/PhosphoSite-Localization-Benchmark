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
# Formal PXD000138 Primary search: MSFragger 4.2 then Percolator 3.7.1.
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
PYTHON="${PHOSLOC_PYTHON:-python}"
IMAGE="${FRAGPIPE_IMAGE:-quay.io/biocontainers/fragpipe:24.0--hdfd78af_0@sha256:075b72f0aa577f5b5939b4890b897c6e72626e98ed1b5e7a79a6b3f8cb7f790e}"
MSF_JAR="${MSFRAGGER_JAR:-/usr/local/share/msfragger-4.2-0/MSFragger-4.2/MSFragger-4.2.jar}"
KEY_FILE="${MSFRAGGER_KEY:-}"
THREADS="${MSFRAGGER_THREADS:-48}"
MSFRAGGER_XMX="${MSFRAGGER_XMX:-96g}"
UNIFIED="$ROOT/results/PXD000138/formal/unified_search"
PARAMS_TEMPLATE="$CODE/configs/primary_msfragger.params"

if [[ -z "$KEY_FILE" || ! -s "$KEY_FILE" ]]; then
  echo "Set MSFRAGGER_KEY to the MSFragger license file" >&2
  exit 2
fi

cd "$ROOT"
"$PYTHON" -m pipelines.prepare_data.pxd000138.prepare_unified_search_inputs --root "$ROOT"
"$PYTHON" -m pipelines.prepare_data.pxd000138.build_target_decoy --root "$ROOT"
"$PYTHON" -m pipelines.prepare_data.pxd000138.configure_unified_search --root "$ROOT"
"$PYTHON" -m pipelines.prepare_data.pxd000138.prepare_formal_search_inputs --root "$ROOT"

WORK="$UNIFIED/formal/primary"
mkdir -p "$WORK/database" "$UNIFIED/logs"
cp -f "$UNIFIED/database/target_decoy.fasta" "$WORK/database/target_decoy.fasta"
python3 - <<PY
from pathlib import Path
src = Path("$UNIFIED/config/primary_msfragger.params").read_text()
lines = []
for line in src.splitlines():
    if line.startswith("database_name"):
        lines.append("database_name = /work/results/PXD000138/formal/unified_search/formal/primary/database/target_decoy.fasta\t\t\t# Frozen PXD000138 Target-Decoy FASTA.")
    elif line.startswith("num_threads"):
        lines.append("num_threads = $THREADS\t\t\t# Search threads.")
    else:
        lines.append(line)
Path("$WORK/primary_msfragger.params").write_text("\n".join(lines) + "\n")
PY

mapfile -t MGFS < <(ls "$WORK/runs/"*.primary.mgf | sort -V)
if [[ ${#MGFS[@]} -ne 96 ]]; then
  echo "expected 96 Primary MGFs, found ${#MGFS[@]}" >&2
  exit 2
fi
REL_MGFS=()
for file in "${MGFS[@]}"; do
  REL_MGFS+=("/work/${file#"$ROOT/"}")
done

LOG="$UNIFIED/logs/msfragger.log"
{
  echo "MSFragger formal Primary search for PXD000138"
  echo "mgfs=${#MGFS[@]}"
} | tee "$LOG"

docker run --rm \
  -u "$(id -u):$(id -g)" \
  -v "$ROOT:/work" \
  -v "$KEY_FILE:/key/msfragger-4.2.key:ro" \
  -e MSFRAGGER_PATH="$MSF_JAR" \
  -w /work \
  "$IMAGE" \
  bash -lc "
    set -euo pipefail
    export MSFRAGGER_LICENSE_KEY_FILE=/key/msfragger-4.2.key
    java -Xmx$MSFRAGGER_XMX -jar '$MSF_JAR' \
      '/work/${WORK#"$ROOT/"}/primary_msfragger.params' \
      ${REL_MGFS[*]}
  " 2>&1 | tee -a "$LOG"

"$PYTHON" -m pipelines.prepare_data.pxd000138.run_formal_percolator --root "$ROOT"
"$PYTHON" -m pipelines.prepare_data.pxd000138.process_formal_unified_search --root "$ROOT"
echo "PXD000138 formal search finished"
