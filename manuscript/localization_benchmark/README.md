# Localization benchmark

## Analysis objective

Measure strict unique-top localization accuracy, coverage and empirical false
localization rate for the ten methods on PXD000138 and PXD031171.

## Required inputs

All paths are relative to `PHOSLOC_DATA`.

- `results/unified_strict_accuracy/figure1/` after the merge and original
  performance stage
- `results/unified_strict_accuracy/figure1/summaries/localization_accuracy_by_dataset.csv`
- `results/manuscript_figures/main/Figure1_Benchmark/ten_dataset_v2/plot_data/dataset_characteristics_distributions.csv`

The merge and original-performance commands write these tables. Redrawing
reads the frozen copies.

## Dependencies

- `phosloc` environment
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

Recompute the merged tables, then redraw:

```bash
python pipelines/localization_benchmark/assemble_nine_method_tables.py
python pipelines/localization_benchmark/merge_prosit_ptm.py
python pipelines/localization_benchmark/recompute_strict_accuracy.py
bash manuscript/localization_benchmark/run.sh
```

Redraw only:

```bash
bash manuscript/localization_benchmark/run.sh
```

## Output locations

- Source panels: `Figure1_Individual_Plots/nature_methods_style/panels/`
- Assembled figure: `Figure1_Individual_Plots/nature_methods_style/assembled/`

## Corresponding manuscript panels

- Figure 1
- Supplementary Figure 1
