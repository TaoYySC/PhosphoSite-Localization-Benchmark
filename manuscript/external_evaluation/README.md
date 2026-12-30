# External evaluation

## Analysis objective

Evaluate expanded diagnostic evidence on the six additional reference
datasets and apply the workflows to the U2OS biological dataset.

## Required inputs

All paths are relative to `PHOSLOC_DATA`. Do not copy these files into the
GitHub repository.

- `Figure5_Prosit_Workspace/evaluation/`
- `Figure5_Prosit_Workspace/evaluation/paired_accuracy.tsv`
- `Figure5_Prosit_Workspace/evaluation/rescue_damage_transitions.tsv`
- `Figure5_Prosit_Workspace/figure5d_22ptm/prosit22_native_rule_tpe_counts.tsv`
- `figure5_real_dataset_flr/native_rule_coverage/nine_tools_native_rule_tpe_summary.tsv`

These tables are written by the additional-dataset and biological-dataset
evaluation stage. Redrawing reads the frozen copies.

## Dependencies

- `phosloc` environment
- `oktoberfest-benchmark` environment for the independent Prosit-PTM run
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

Recompute the evaluation tables, then redraw:

```bash
python adapters/prosit_ptm/extract_scores.py
python pipelines/external_evaluation/validation/evaluate_external.py
python pipelines/external_evaluation/validation/analyze_external_groups.py
python pipelines/external_evaluation/u2os/nine_tools_tpe.py
python pipelines/external_evaluation/u2os/summarize_native_rule_tpe.py
python pipelines/external_evaluation/prosit_22ptm.py
python pipelines/statistics/paired_statistics.py
bash manuscript/external_evaluation/run.sh
```

Redraw only:

```bash
bash manuscript/external_evaluation/run.sh
```

## Output locations

- Source panels: `Figure1_Individual_Plots/nature_methods_style/panels/`
- Assembled figure: `Figure1_Individual_Plots/nature_methods_style/assembled/`
- Evaluation tables: `Figure5_Prosit_Workspace/evaluation/`
- Prosit 22PTM counts: `Figure5_Prosit_Workspace/figure5d_22ptm/prosit22_native_rule_tpe_counts.tsv`
- Native-rule coverage: `figure5_real_dataset_flr/native_rule_coverage/nine_tools_native_rule_tpe_summary.tsv`

## Corresponding manuscript panels

- Figure 5
- Supplementary Figure 5
