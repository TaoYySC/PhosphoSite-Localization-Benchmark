# Evidence integration

Paper figure: Figure 4.

This analysis tests whether expanded diagnostic evidence improves localization accuracy when combined with the original method scores.

Required frozen input: `results/unified_strict_accuracy/figure4/` in `PHOSLOC_DATA`.

Redraw:

```bash
bash manuscript/evidence_integration/run.sh
```

Recompute before redrawing:

```bash
python pipelines/evidence_integration/build_features.py
python pipelines/evidence_integration/fit_evaluate.py
bash manuscript/evidence_integration/run.sh
```

Outputs go to `Figure1_Individual_Plots/nature_methods_style/`.
