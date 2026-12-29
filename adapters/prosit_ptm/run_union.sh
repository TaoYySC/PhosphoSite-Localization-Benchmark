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
cd "$CODE/adapters/prosit_ptm"
MAX_ATTEMPTS=3 bash run_dataset.sh PXD013210_union && echo OK_PXD013210_union || echo FAIL_PXD013210_union
MAX_ATTEMPTS=3 bash run_dataset.sh PXD007058_union && echo OK_PXD007058_union || echo FAIL_PXD007058_union
MAX_ATTEMPTS=8 bash run_dataset.sh PXD008707_union && echo OK_PXD008707_union || echo FAIL_PXD008707_union
echo UNION_DONE
