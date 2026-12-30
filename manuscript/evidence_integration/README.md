# Evidence integration

## Analysis objective

Fit candidate-reranking models that combine original method scores with
expanded diagnostic evidence, then evaluate held-out G2 and G3 cohorts.

## Required inputs

All paths are relative to `PHOSLOC_DATA`.

- `results/unified_strict_accuracy/figure4/`
- `results/unified_strict_accuracy/figure4/results/rank_transition_counts.tsv`
- `results/unified_strict_accuracy/figure4/results/best_accuracy.tsv`
- Integration feature tables written by the expansion stage

## Dependencies

- `phosloc` environment
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

Recompute the integration tables, then redraw:

```bash
python pipelines/evidence_integration/build_features.py
python pipelines/evidence_integration/fit_evaluate.py
python pipelines/evidence_integration/ablation.py
python pipelines/statistics/paired_statistics.py
bash manuscript/evidence_integration/run.sh
```

Redraw only:

```bash
bash manuscript/evidence_integration/run.sh
```

## Output locations

- Source panels: `Figure1_Individual_Plots/nature_methods_style/panels/`
- Assembled figure: `Figure1_Individual_Plots/nature_methods_style/assembled/`
- Integration tables: `results/unified_strict_accuracy/figure4/`

## Corresponding manuscript panels

- Figure 4
- Supplementary Figure 4
