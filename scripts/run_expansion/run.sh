#!/usr/bin/env bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
: "${PHOSLOC_DATA:?Set PHOSLOC_DATA to the data project root}"

python pipelines/diagnostic_evidence/run_theoretical_feature_analysis.py
bash pipelines/diagnostic_evidence/run_spectral_evidence.sh --mode full
python pipelines/diagnostic_evidence/build_primary_geometry.py
python pipelines/diagnostic_evidence/prepare_directional_pairs.py
python pipelines/diagnostic_evidence/count_reliable_direction.py
python pipelines/diagnostic_evidence/recompute_strict_disagreement.py
python pipelines/diagnostic_evidence/build_error_recovery_panels.py
python pipelines/evidence_recovery/build_strict_cohorts.py
python pipelines/evidence_recovery/export_strict_nodes.py
python pipelines/evidence_recovery/prepare_recovery_inputs.py
python pipelines/evidence_recovery/export_predicted_nodes.py
bash pipelines/evidence_recovery/run_shards.sh \
  pipelines/evidence_recovery/updated/replay_pairwise_recovery.py \
  "$PHOSLOC_DATA/Figure3_Figure4_TP_Definitions/Figure3_Updated"
python pipelines/evidence_recovery/merge_shards.py \
  "$PHOSLOC_DATA/Figure3_Figure4_TP_Definitions/Figure3_Updated/source_data" \
  "$PHOSLOC_DATA/Figure3_Figure4_TP_Definitions/Figure3_Updated/tables"
python pipelines/evidence_recovery/updated/summarize_updated.py
bash pipelines/evidence_recovery/run_shards.sh \
  pipelines/evidence_recovery/reconstructed/replay_strict_calls.py \
  "$PHOSLOC_DATA/Figure3_Figure4_TP_Definitions/Figure3_Reconstructed"
python pipelines/evidence_recovery/merge_dirs.py \
  "$PHOSLOC_DATA/Figure3_Figure4_TP_Definitions/Figure3_Reconstructed/scripts/data"
python pipelines/evidence_recovery/reconstructed/analyze_reconstructed.py
python pipelines/evidence_integration/build_features.py
