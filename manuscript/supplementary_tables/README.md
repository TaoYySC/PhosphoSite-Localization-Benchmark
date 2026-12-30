# Supplementary tables

## Analysis objective

Document the summary and statistical tables that support the manuscript
figures. The generated workbooks stay in the data root.

## Required inputs

All paths are relative to `PHOSLOC_DATA`.

- Frozen accuracy, coverage and paired-statistics tables
- Method and dataset notes used to compile Table 1 and Supplementary Tables 1-5

## Dependencies

- `phosloc` environment
- `openpyxl` from `requirements/phosloc.txt`
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

After the figure analyses have written their summary tables, compute the
paired statistics with:

```bash
python pipelines/statistics/paired_statistics.py
```

## Output locations

Table 1 and Supplementary Tables 1-5 remain outside this repository, in the
data-root manuscript table directory.

## Corresponding manuscript panels

- Table 1: evaluated methods
- Supplementary Table 1: datasets
- Supplementary Table 2: implementation and coverage
- Supplementary Table 3: diagnostic evidence definitions
- Supplementary Table 4: paired statistical comparisons
- Supplementary Table 5: U2OS site summaries
