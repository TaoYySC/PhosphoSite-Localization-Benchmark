# Evidence recovery

Paper figure: Figure 3.

This analysis measures how theoretical and predicted fragment expansion recovers discriminative localization evidence.

Required frozen input: `Figure3_Figure4_TP_Definitions/` in `PHOSLOC_DATA`.

Redraw:

```bash
bash manuscript/evidence_recovery/run.sh
```

Recompute before redrawing:

```bash
python pipelines/evidence_recovery/build_strict_cohorts.py
bash manuscript/evidence_recovery/run.sh
```

Outputs go to `Figure1_Individual_Plots/nature_methods_style/`.
