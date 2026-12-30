# Diagnostic evidence

## Analysis objective

Relate diagnostic fragment availability and experimental coverage to
unique-top localization disagreement on the two primary reference datasets.

## Required inputs

All paths are relative to `PHOSLOC_DATA`.

- `results/unified_strict_accuracy/figure2/`
- `results/unified_strict_accuracy/figure2/tables/F_method_counts.tsv`
- `results/pairwise_diagnostic_information_v1/figure2_ef/`
- Merged ten-method evaluation tables from the original localization stage

## Dependencies

- `phosloc` environment
- `PYTHONPATH` including the repository root and `src/`
- `PHOSLOC_DATA` set to the data root

## Execution commands

Recompute the diagnostic tables, then redraw:

```bash
python pipelines/diagnostic_evidence/run_theoretical_feature_analysis.py
bash pipelines/diagnostic_evidence/run_spectral_evidence.sh --mode full
python pipelines/diagnostic_evidence/build_primary_geometry.py
python pipelines/diagnostic_evidence/prepare_directional_pairs.py
python pipelines/diagnostic_evidence/count_reliable_direction.py
python pipelines/diagnostic_evidence/recompute_strict_disagreement.py
python pipelines/diagnostic_evidence/build_error_recovery_panels.py
bash manuscript/diagnostic_evidence/run.sh
```

Redraw only:

```bash
bash manuscript/diagnostic_evidence/run.sh
```

## Output locations

- Source panels: `Figure1_Individual_Plots/nature_methods_style/panels/`
- Assembled figure: `Figure1_Individual_Plots/nature_methods_style/assembled/`
- Diagnostic tables: `results/unified_strict_accuracy/figure2/`

## Corresponding manuscript panels

- Figure 2
- Supplementary Figure 2
