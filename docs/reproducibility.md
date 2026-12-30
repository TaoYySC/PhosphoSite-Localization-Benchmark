# Reproducibility

All analysis commands assume:

```bash
conda activate phosloc
export PHOSLOC_DATA=/path/to/data-root
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Outputs are written under `PHOSLOC_DATA`. This repository stores only code and documentation.

## Analysis names

| Analysis | Code directory | Paper figure |
| --- | --- | --- |
| Localization benchmark | `pipelines/localization_benchmark/` | Figure 1 |
| Diagnostic evidence | `pipelines/diagnostic_evidence/` | Figure 2 |
| Evidence recovery | `pipelines/evidence_recovery/` | Figure 3 |
| Evidence integration | `pipelines/evidence_integration/` | Figure 4 |
| External evaluation | `pipelines/external_evaluation/` | Figure 5 |

## 1. Download data and third-party tools

```bash
bash scripts/download_data/download.sh
```

This downloads the automatic tool catalog, public datasets and model weights. Three items remain manual:

- Andromeda source at `tools/Andromeda/code_andromeda`
- `IMP.PhosphoRS.dll`
- `MSFRAGGER_KEY`

Then build the patched localizers:

```bash
bash scripts/build_ascorepro.sh
bash scripts/build_ptmprophet.sh
```

## 2. Preprocess the datasets

```bash
bash scripts/run_benchmark/run.sh prepare
```

This stage:

1. Rebuilds design and mapping tables.
2. Converts and searches PXD000138.
3. Converts and preprocesses PXD031171, then builds the shared candidate package.
4. Runs the Phase 0-6 preprocess for the six additional reference datasets.
5. Preprocesses the U2OS biological dataset.
6. Assembles the localization input tables from the current preprocess products.

## 3. Run the nine native localization methods

```bash
bash scripts/run_benchmark/run.sh localize
```

This first rebuilds the localization input tables if needed, then runs PhosphoRS, AScorePro, PTMProphet, LuciPHOr2, MaxQuant, DeepFLR, DeepMS2-phospho, DeepRescore2 and PhosSight on the manuscript datasets, including the U2OS cohort. The localization runner reads the assembled inputs under `results/nine_method_benchmark/manuscript_prepared_inputs/`.

## 4. Run Prosit-PTM independently

```bash
bash scripts/run_prosit/run.sh all
```

This stages and runs the paper-native Oktoberfest/Prosit-22PTM protocol for the two primary datasets, the six additional datasets and U2OS. After the two primary runs finish, the same entry evaluates the fixed localization cohort and writes `evaluation/fixed_cohort_localization.tsv`. The run needs the `oktoberfest-benchmark` environment. Figure 1 uses `loc_prob`; candidate reranking uses Percolator localization scores from the same runs.

## 5. Merge the ten method results

## 6. Compute original localization performance

```bash
bash scripts/run_benchmark/run.sh merge
```

This first assembles the nine-method `ten_dataset_v2` tables from the manuscript localization runs, then merges Prosit-PTM into the localization tables and recomputes strict unique-top accuracy, coverage and related Figure 1 tables. Diagnostic expansion and later evaluation stages read these merged tables and do not repeat the merge.

A localization call is correct only when the unique top candidate matches the reference site. Tied calls stay in the denominator and count as incorrect.

## 7. Analyze and expand diagnostic information

```bash
bash scripts/run_expansion/run.sh
```

This rebuilds theoretical fragment features, full spectral evidence, unique-top disagreement classes, recovery cohorts, recovery analysis and integration features. It uses the merged ten-method tables from steps 5 and 6.

## 8. Train models and rerank candidates

## 9. Evaluate additional and biological datasets

```bash
bash scripts/run_evaluation/run.sh
```

This refits the integration models, runs the ablation models, extracts Prosit candidate scores, evaluates the ten methods on the additional datasets with within-dataset fivefold family cross-validation, summarizes G2/G3, counts U2OS protein sites, converts those counts into the Figure 5D summary table and computes the paired family statistics.

## 10. Generate the manuscript figures

```bash
python pipelines/figures/run_all.py
```

This redraws the five main analyses and the supplementary panels from the frozen tables under `PHOSLOC_DATA`.

## Redraw only

If the frozen analysis tables are already in the data root:

```bash
python pipelines/figures/run_all.py
```

Or redraw one analysis:

```bash
bash manuscript/localization_benchmark/run.sh
bash manuscript/diagnostic_evidence/run.sh
bash manuscript/evidence_recovery/run.sh
bash manuscript/evidence_integration/run.sh
bash manuscript/external_evaluation/run.sh
```

## Required frozen tables for redrawing

| Analysis | Main input under `PHOSLOC_DATA` |
| --- | --- |
| Localization benchmark | `results/unified_strict_accuracy/figure1/` |
| Diagnostic evidence | `results/unified_strict_accuracy/figure2/` |
| Evidence recovery | `Figure3_Figure4_TP_Definitions/` |
| Evidence integration | `results/unified_strict_accuracy/figure4/` |
| External evaluation | `Figure5_Prosit_Workspace/evaluation/` |
