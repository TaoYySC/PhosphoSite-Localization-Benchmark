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
set -eu
R="$DATA"
WORK="$R/figure5_real_dataset_flr/native_recovery"
for ds in PXD013210 PXD014525 PXD007058 PXD023665 PXD008707 PXD000759 PXD028601; do
    base="$R/results/three_methods_reproduction/LuciPHOr2/$ds/full"
    if [ "$ds" = PXD023665 ]; then base="$R/results/$ds/nine_tools/LuciPHOr2/$ds/full"; fi
    mkdir -p "$WORK/luci/$ds"
    (cd "$WORK/luci/$ds"
    test ! -e all_scores.debug || exit 0
    sed -E "s@^SPECTRUM_PATH = .*@SPECTRUM_PATH = $base/spectra@;s@^INPUT_DATA = .*@INPUT_DATA = $base/luciphor_input.tsv@;s@^OUTPUT_FILE = .*@OUTPUT_FILE = $PWD/winners.tsv@;s/^DEBUG_MODE = .*/DEBUG_MODE = 2/;s/^RUN_MODE = .*/RUN_MODE = 1/;s/^NUM_THREADS = .*/NUM_THREADS = 1/" "$base/luciphor2.cfg" > run.cfg
    "${CONDA_ROOT:-$HOME/miniconda3}/envs/interproscan/bin/java" -Xmx8g -jar "$R/tools/luciphor2/luciphor2_1.jar" run.cfg > run.log 2>&1)
done
