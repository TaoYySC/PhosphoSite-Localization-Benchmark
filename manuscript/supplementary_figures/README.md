# Supplementary figures

## Analysis objective

Redraw the supplementary panels that accompany the five main analyses.

## Required inputs

All paths are relative to `PHOSLOC_DATA`.

- `results/unified_strict_accuracy/figure1/`
- `results/unified_strict_accuracy/figure2/`
- `Figure3_Figure4_TP_Definitions/`
- `results/unified_strict_accuracy/figure4/`
- `Figure5_Prosit_Workspace/evaluation/`

## Dependencies

- `phosloc` environment
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

```bash
bash manuscript/supplementary_figures/run.sh
```

This calls `python pipelines/figures/run_all.py`.

## Output locations

- Source panels: `Figure1_Individual_Plots/nature_methods_style/panels/`
- Assembled figures: `Figure1_Individual_Plots/nature_methods_style/assembled/`

## Corresponding manuscript panels

- Supplementary Figures 1-5
