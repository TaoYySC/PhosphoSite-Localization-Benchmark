# External evaluation

Paper figure: Figure 5.

This analysis evaluates expanded diagnostic evidence on additional reference datasets and applies the workflows to the U2OS biological dataset.

Required frozen input: `Figure5_Prosit_Workspace/evaluation/` in `PHOSLOC_DATA`.

Redraw:

```bash
bash manuscript/external_evaluation/run.sh
```

Recompute before redrawing:

```bash
python pipelines/external_evaluation/validation/evaluate_external.py
bash manuscript/external_evaluation/run.sh
```

Outputs go to `Figure1_Individual_Plots/nature_methods_style/`.
