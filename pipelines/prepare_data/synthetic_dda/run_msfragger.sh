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
# Phase 3: MSFragger 4.2 + Percolator (FragPipe 24 container), PXD000138-style.
set -euo pipefail
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$DATA"
PXD="${1:?usage: run_msfragger.sh <PXD>}"
PYTHON="${PHOSLOC_PYTHON:-python}"
IMAGE="${FRAGPIPE_IMAGE:-quay.io/biocontainers/fragpipe:24.0--hdfd78af_0@sha256:075b72f0aa577f5b5939b4890b897c6e72626e98ed1b5e7a79a6b3f8cb7f790e}"
MSF_JAR="${MSFRAGGER_JAR:-/usr/local/share/msfragger-4.2-0/MSFragger-4.2/MSFragger-4.2.jar}"
PERCOLATOR="${PERCOLATOR_BIN:-/usr/local/share/fragpipe-24.0-0/tools/percolator_3_7_1/linux/percolator}"
KEY_FILE="${MSFRAGGER_KEY:-}"
THREADS="${MSFRAGGER_THREADS:-48}"
MSFRAGGER_XMX="${MSFRAGGER_XMX:-96g}"
GATE="$ROOT/results/$PXD/preprocess/phase1_gate.json"
UNIFIED="$ROOT/results/$PXD/formal/unified_search"
PARAMS_TEMPLATE="$CODE/configs/primary_msfragger.params"
if [[ ! -s "$PARAMS_TEMPLATE" ]]; then
  PARAMS_TEMPLATE="$ROOT/results/PXD000138/formal/unified_search/config/primary_msfragger.params"
fi

cd "$ROOT"
decision="$("$PYTHON" - <<PY
import json
from pathlib import Path
p=Path("$GATE")
print(json.loads(p.read_text()).get("decision","hold") if p.is_file() else "hold")
PY
)"
if [[ "$decision" != "pass" ]]; then
  echo "HOLD: skip MSFragger for $PXD (phase1=$decision)" >&2
  exit 0
fi

"$PYTHON" -m pipelines.prepare_data.synthetic_dda.build_fasta "$PXD"
mkdir -p "$UNIFIED/config" "$UNIFIED/formal/primary" "$UNIFIED/normalized" "$UNIFIED/logs"

# Prepare search MGFs (TITLE rewrite) from formal spectra
"$PYTHON" - <<PY
import csv, json
from pathlib import Path
from pipelines.prepare_data.synthetic_dda.config import load_dataset, resolve_path
from pipelines.prepare_data.synthetic_dda.normalize_mgf_titles import normalize_titles

root = Path("$ROOT")
cfg = load_dataset("$PXD", root=root)
out_dir = root / "results/$PXD/formal/unified_search/formal/primary/runs"
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
for run in cfg.get("runs") or []:
    run_id = run["run_id"]
    raw_file = run["raw_file"]
    src = root / f"results/$PXD/formal/spectra/{run_id}/{run_id}.mgf"
    if not src.is_file():
        raise SystemExit(f"missing converted MGF: {src}")
    dst = out_dir / f"{run_id}.primary.mgf"
    audit = normalize_titles(src, dst, raw_file, min_charge=2, max_charge=6)
    audit["run_id"] = run_id
    if int(audit.get("spectrum_count") or 0) <= 0:
        raise SystemExit(
            f"normalize_titles produced empty search MGF for {run_id}: "
            f"source_spectra={audit.get('source_spectrum_count')} "
            f"excluded={audit.get('excluded_spectrum_count')} dst={dst}"
        )
    rows.append(audit)
manifest = root / "results/$PXD/formal/unified_search/config/search_input_manifest.tsv"
fields = ["run_id","raw_file","source","destination","spectrum_count","excluded_spectrum_count","charge_missing_count"]
with manifest.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({
            "run_id": r.get("run_id",""),
            "raw_file": Path(r.get("destination","")).stem.replace(".primary","") + ".raw",
            "source": r.get("source",""),
            "destination": r.get("destination",""),
            "spectrum_count": r.get("spectrum_count",""),
            "excluded_spectrum_count": r.get("excluded_spectrum_count",""),
            "charge_missing_count": r.get("charge_missing_count",""),
        })
print(f"prepared {len(rows)} MGFs -> {manifest}")
PY

# Materialize params with local database path and thread count
PARAMS="$UNIFIED/config/primary_msfragger.params"
DB_HOST="$UNIFIED/database/target_decoy.fasta"
DB_IN_CONTAINER="/work/results/$PXD/formal/unified_search/database/target_decoy.fasta"
python3 - <<PY
from pathlib import Path
src = Path("$PARAMS_TEMPLATE").read_text()
lines = []
for line in src.splitlines():
    if line.startswith("database_name"):
        lines.append("database_name = $DB_IN_CONTAINER\t\t\t# pilot target-decoy")
    elif line.startswith("num_threads"):
        lines.append("num_threads = $THREADS\t\t\t# pilot threads")
    else:
        lines.append(line)
# PXD004573 synthetic library: Comet used SILAC heavy K/R + 20 ppm (see dda_iprophet.pep.xml).
if "$PXD" == "PXD004573":
    patched = []
    for line in lines:
        if line.startswith("precursor_mass_lower"):
            patched.append("precursor_mass_lower = -20\t\t\t# TripleTOF / Comet 20 ppm")
        elif line.startswith("precursor_mass_upper"):
            patched.append("precursor_mass_upper = 20\t\t\t# TripleTOF / Comet 20 ppm")
        elif line.startswith("max_variable_mods_per_peptide"):
            patched.append("max_variable_mods_per_peptide = 5\t\t\t# match Comet")
        elif line.startswith("variable_mod_03"):
            continue
        elif line.startswith("variable_mod_04"):
            continue
        elif line.startswith("# variable_mod_03"):
            patched.append("variable_mod_03 = 8.014199 K 1\t\t\t# SILAC heavy K")
        elif line.startswith("# variable_mod_04"):
            patched.append("variable_mod_04 = 10.008269 R 1\t\t\t# SILAC heavy R")
        else:
            patched.append(line)
    if not any(l.startswith("variable_mod_03") for l in patched):
        patched.append("variable_mod_03 = 8.014199 K 1\t\t\t# SILAC heavy K")
        patched.append("variable_mod_04 = 10.008269 R 1\t\t\t# SILAC heavy R")
    lines = patched
Path("$PARAMS").write_text("\n".join(lines) + "\n")
print("wrote", "$PARAMS")
PY

# Collect MGF list
mapfile -t MGFS < <(ls "$UNIFIED/formal/primary/runs/"*.primary.mgf)
if [[ ${#MGFS[@]} -eq 0 ]]; then
  echo "no search MGFs" >&2
  exit 2
fi

# Mount key read-only; run MSFragger inside FragPipe image
WORK="$UNIFIED/formal/primary"
LOG="$UNIFIED/logs/msfragger.log"
{
  echo "MSFragger pilot search for $PXD"
  echo "mgfs=${#MGFS[@]}"
} | tee "$LOG"

# Copy params + db into work-relative layout for container /work
mkdir -p "$WORK/database"
cp -f "$DB_HOST" "$WORK/database/target_decoy.fasta"
cp -f "$PARAMS" "$WORK/primary_msfragger.params"

# Build file list relative to ROOT for docker
REL_MGFS=()
for f in "${MGFS[@]}"; do
  REL_MGFS+=("/work/${f#"$ROOT/"}")
done

docker run --rm \
  -u "$(id -u):$(id -g)" \
  -v "$ROOT:/work" \
  -v "$KEY_FILE:/key/msfragger-4.2.key:ro" \
  -e MSFRAGGER_PATH="$MSF_JAR" \
  -w /work \
  "$IMAGE" \
  bash -lc "
    set -euo pipefail
    # License key expected beside jar by some builds; also export path
    export MSFRAGGER_LICENSE_KEY_FILE=/key/msfragger-4.2.key
    java -Xmx$MSFRAGGER_XMX -jar '$MSF_JAR' \
      '/work/${WORK#"$ROOT/"}/primary_msfragger.params' \
      ${REL_MGFS[*]}
  " 2>&1 | tee -a "$LOG"

# Percolator on concatenated PIN if produced (PIN sits next to each MGF)
if compgen -G "$WORK/runs/*.pin" > /dev/null; then
  CAT_PIN="$WORK/combined.pin"
  export WORK
  "$PYTHON" - <<'PY'
from pathlib import Path
import os
work = Path(os.environ["WORK"])
pins = sorted((work / "runs").glob("*.pin"))
out = work / "combined.pin"
header = None
rows = []
for path in pins:
    lines = path.read_text().splitlines()
    if not lines:
        continue
    if header is None:
        header = lines[0]
    rows.extend(lines[1:])
out.write_text(header + "\n" + "\n".join(rows) + "\n")
print("combined pin", out, "rows", len(rows))
PY
  set +e
  docker run --rm \
    -u "$(id -u):$(id -g)" \
    -v "$ROOT:/work" \
    -w /work \
    "$IMAGE" \
    "$PERCOLATOR" --only-psms --post-processing-tdc --search-input concatenated --seed 1 --no-analytics \
      -r "/work/${WORK#"$ROOT/"}/percolator.target.psms.txt" \
      -B "/work/${WORK#"$ROOT/"}/percolator.decoy.psms.txt" \
      "/work/${CAT_PIN#"$ROOT/"}" \
      2>&1 | tee -a "$UNIFIED/logs/percolator.log"
  PERC_RC=${PIPESTATUS[0]}
  set -e
  if [[ "$PERC_RC" -ne 0 ]]; then
    echo "WARN: Percolator failed (rc=$PERC_RC); normalizing MSFragger TSV without q-values" | tee -a "$LOG"
  fi
  "$PYTHON" -m pipelines.prepare_data.synthetic_dda.normalize_msfragger "$PXD"
else
  echo "WARNING: no PIN outputs found; attempting TSV-only normalize" | tee -a "$LOG"
  "$PYTHON" -m pipelines.prepare_data.synthetic_dda.normalize_msfragger "$PXD" || true
fi

echo "MSFragger stage finished for $PXD"
