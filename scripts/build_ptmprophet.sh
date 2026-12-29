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

TOOL_REPO="$DATA/tools/philosopher"
TOOL_COMMIT="40679550080261102e28d91cab37b7e461640287"
RESOURCE_PATH="lib/ext/ptmprophet/unix/bindata.go.zip"
RESOURCE_SHA256="151c8b5c64eb70900fdc9f155334a3b1a773a7dd6ce61405ff16bed3e787a5c1"
BINARY_SHA256="e61844d980ed4cfbf1badd992bbb2d4d2ec3de4aa957a90b203c0e7e9694a739"
RUN_ROOT="${1:-$DATA/results/PTMProphet/reproduction}"
PYTHON="${PHOSLOC_PYTHON:-python}"

if [[ ! -d "$TOOL_REPO" ]]; then
  printf 'Missing %s; run scripts/download_tools.py --download --only code\n' "$TOOL_REPO" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/build"
RUN_ROOT="$(cd "$RUN_ROOT" && pwd)"
RESOURCE="$RUN_ROOT/build/bindata.go.zip"
BINARY="$RUN_ROOT/build/PTMProphetParser"

if [[ -d "$TOOL_REPO/.git" ]]; then
  git -C "$TOOL_REPO" show "$TOOL_COMMIT:$RESOURCE_PATH" > "$RESOURCE"
else
  test -s "$TOOL_REPO/$RESOURCE_PATH"
  cp -f "$TOOL_REPO/$RESOURCE_PATH" "$RESOURCE"
fi
echo "$RESOURCE_SHA256  $RESOURCE" | sha256sum --check --status
"$PYTHON" "$CODE/scripts/extract_ptmprophet.py" --archive "$RESOURCE" --output "$BINARY"
echo "$BINARY_SHA256  $BINARY" | sha256sum --check --status
printf 'PTMProphet build completed: %s\n' "$BINARY"
