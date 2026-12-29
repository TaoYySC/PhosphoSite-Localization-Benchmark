# Supplementary tables

## Analysis objective

Document the summary and statistical tables that support the manuscript
figures. The generated workbooks stay in the data root.

## Required input files

- Frozen accuracy, coverage and paired-statistics tables in `PHOSLOC_DATA`
- Method and dataset notes used to compile Table 1 and Supplementary Tables 1-5

## Dependencies

- `phosloc` environment
- `openpyxl` from `requirements/phosloc.txt`

## Execution commands

This repository does not store the table-generation workbooks. After the
figure analyses have written their summary tables, inspect the frozen outputs
listed in `docs/reproducibility.md` and `docs/data_availability.md`.

## Expected outputs

Table 1 and Supplementary Tables 1-5 remain outside this repository, in the
data-root manuscript table directory used for the paper.

## Corresponding manuscript panels

- Table 1: evaluated methods
- Supplementary Table 1: datasets
- Supplementary Table 2: implementation and coverage
- Supplementary Table 3: diagnostic evidence definitions
- Supplementary Table 4: paired statistical comparisons
- Supplementary Table 5: U2OS site summaries
