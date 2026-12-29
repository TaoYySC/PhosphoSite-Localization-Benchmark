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

## 1. Download tools and data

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

## 2. Prepare datasets

```bash
bash scripts/run_benchmark/run.sh prepare
```

This stage:

1. Rebuilds design and mapping tables.
2. Converts and searches PXD000138.
3. Converts and preprocesses PXD031171, then builds the shared candidate package.
4. Runs the Phase 0-6 preprocess for the six additional reference datasets.
5. Preprocesses the U2OS biological dataset.

## 3. Run localization methods

```bash
bash scripts/run_benchmark/run.sh localize
```

This runs the nine-method campaign on frozen inputs. Prosit-PTM is a separate paper-native Oktoberfest run and needs the `oktoberfest-benchmark` environment. After the Prosit runs exist, merge them into the localization benchmark:

```bash
python pipelines/localization_benchmark/merge_prosit_ptm.py
python pipelines/localization_benchmark/recompute_strict_accuracy.py
```

## 4. Expand diagnostic evidence

```bash
bash scripts/run_expansion/run.sh
```

This rebuilds theoretical fragment features, spectral evidence, disagreement tables, recovery cohorts and integration features.

## 5. Evaluate and redraw

```bash
bash scripts/run_evaluation/run.sh
```

This refits the integration models, evaluates the external datasets, and redraws the five main analyses plus the supplementary panels.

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

A localization call is correct only when the unique top candidate matches the reference site. Tied calls stay in the denominator and count as incorrect.
