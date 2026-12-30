# Evidence recovery

## Analysis objective

Measure how theoretical and predicted fragment expansion recovers
discriminative localization evidence on the two primary reference datasets.

## Required inputs

All paths are relative to `PHOSLOC_DATA`.

- `Figure3_Figure4_TP_Definitions/`
- `Figure3_Figure4_TP_Definitions/Figure3_E1_With_Baseline/summary.tsv`
- Recovery shards and merged source tables written by the expansion stage

## Dependencies

- `phosloc` environment
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

Recompute the recovery tables, then redraw:

```bash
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
bash manuscript/evidence_recovery/run.sh
```

Redraw only:

```bash
bash manuscript/evidence_recovery/run.sh
```

## Output locations

- Source panels: `Figure1_Individual_Plots/nature_methods_style/panels/`
- Assembled figure: `Figure1_Individual_Plots/nature_methods_style/assembled/`
- Recovery tables: `Figure3_Figure4_TP_Definitions/`

## Corresponding manuscript panels

- Figure 3
- Supplementary Figure 3
