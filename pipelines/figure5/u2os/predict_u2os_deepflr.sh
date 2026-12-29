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
WORK="$DATA/figure5_real_dataset_flr/native_recovery"
T="$DATA/tools/DeepFLR"
P=${CONDA_ROOT:-$HOME/miniconda3}/envs/deepflr/bin/python
export PATH="${CONDA_ROOT:-$HOME/miniconda3}/envs/deepflr/bin:$PATH"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK/runtime"
cd "$WORK"
git -C "$T" archive fda23f999094769e944a41ba386b24c742bccc8a | tar -x -C runtime
ln -sf "$T"/phosT/best__* runtime/phosT/
sha256sum "$T"/phosT/best__* > checkpoint.sha256
"$P" "$CODE/adapters/deepflr/run_seeded.py" --seed 101 runtime/sequence_generation/Targetdecoy_phosphopeptides_generation_mono.py --inputfile "$WORK/generator.tsv" --outputfile "$WORK/native.csv"
cd runtime
"$P" replace.py --do_decoy --no_target --inputfile "$WORK/native.csv" --outputfile "$WORK/predicted.json"
