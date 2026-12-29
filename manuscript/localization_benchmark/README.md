# Localization benchmark

Paper figure: Figure 1.

This analysis measures strict localization accuracy and empirical false localization rate for the ten methods on PXD000138 and PXD031171.

Required frozen input: `results/unified_strict_accuracy/figure1/` in `PHOSLOC_DATA`.

Redraw:

```bash
bash manuscript/localization_benchmark/run.sh
```

Recompute before redrawing:

```bash
python pipelines/localization_benchmark/merge_prosit_ptm.py
python pipelines/localization_benchmark/recompute_strict_accuracy.py
bash manuscript/localization_benchmark/run.sh
```

Outputs go to `Figure1_Individual_Plots/nature_methods_style/`.
