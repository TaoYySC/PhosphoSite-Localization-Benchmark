# Supplementary tables

## Analysis objective

Document the sources of Table 1 and Supplementary Tables 1-5. Generated
workbooks stay in the data root. This repository keeps the source
documentation and calculation scripts.

## Table sources

| Table | Content | Generation source |
| --- | --- | --- |
| Table 1 | Method characteristics | Method documentation in `docs/methods.md` and `configs/methods/methods.yaml` |
| Supplementary Table 1 | Dataset characteristics | Dataset configurations in `configs/datasets/` and `docs/datasets.md` |
| Supplementary Table 2 | Implementation settings | Method configurations in `configs/methods/` and adapter parameter files |
| Supplementary Table 3 | Diagnostic evidence definitions | Evidence expansion modules in `pipelines/diagnostic_evidence/` and `docs/diagnostic_evidence.md` |
| Supplementary Table 4 | Paired statistical analysis | `pipelines/statistics/paired_statistics.py` |
| Supplementary Table 5 | Biological phosphosite coverage | U2OS evaluation scripts in `pipelines/external_evaluation/u2os/` |

## Required inputs

All generated tables stay under `PHOSLOC_DATA`.

- Method and dataset documentation listed above
- Frozen accuracy, coverage and paired-statistics tables written by the evaluation stage
- U2OS native-rule coverage tables written by the biological-dataset evaluation scripts

## Dependencies

- `phosloc` environment
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

After the figure analyses have written their summary tables, compute the
paired statistics with:

```bash
python pipelines/statistics/paired_statistics.py
```

U2OS protein-site coverage is written by:

```bash
python pipelines/external_evaluation/u2os/nine_tools_tpe.py
python pipelines/external_evaluation/u2os/summarize_native_rule_tpe.py
```

## Output locations

Table 1 and Supplementary Tables 1-5 remain outside this repository, in the
data-root manuscript table directory. Spreadsheet exports are optional and
are not required to recover the table contents.

## Corresponding manuscript panels

- Table 1: evaluated methods
- Supplementary Table 1: datasets
- Supplementary Table 2: implementation and coverage
- Supplementary Table 3: diagnostic evidence definitions
- Supplementary Table 4: paired statistical comparisons
- Supplementary Table 5: U2OS site summaries
