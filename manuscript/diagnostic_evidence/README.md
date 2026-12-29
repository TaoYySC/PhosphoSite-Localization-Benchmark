# Diagnostic evidence

Paper figure: Figure 2.

This analysis relates diagnostic fragment availability to localization disagreement on the two primary reference datasets.

Required frozen input: `results/unified_strict_accuracy/figure2/` in `PHOSLOC_DATA`.

Redraw:

```bash
bash manuscript/diagnostic_evidence/run.sh
```

Recompute before redrawing:

```bash
python pipelines/diagnostic_evidence/run_theoretical_feature_analysis.py
bash pipelines/diagnostic_evidence/run_spectral_evidence.sh
python pipelines/diagnostic_evidence/recompute_strict_disagreement.py
bash manuscript/diagnostic_evidence/run.sh
```

Outputs go to `Figure1_Individual_Plots/nature_methods_style/`.
