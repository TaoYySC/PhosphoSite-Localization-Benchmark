# Manuscript analyses

Each directory is named by the analysis, not by the figure number.

| Analysis | Directory | Paper figure |
| --- | --- | --- |
| Localization benchmark | [localization_benchmark](localization_benchmark/README.md) | Figure 1 |
| Diagnostic evidence | [diagnostic_evidence](diagnostic_evidence/README.md) | Figure 2 |
| Evidence recovery | [evidence_recovery](evidence_recovery/README.md) | Figure 3 |
| Evidence integration | [evidence_integration](evidence_integration/README.md) | Figure 4 |
| External evaluation | [external_evaluation](external_evaluation/README.md) | Figure 5 |
| Supporting panels | [supplementary_figures](supplementary_figures/README.md) | Supplementary Figures |
| Summary tables | [supplementary_tables](supplementary_tables/README.md) | Supplementary Tables |

Redraw one analysis from frozen tables:

```bash
bash manuscript/localization_benchmark/run.sh
bash manuscript/diagnostic_evidence/run.sh
bash manuscript/evidence_recovery/run.sh
bash manuscript/evidence_integration/run.sh
bash manuscript/external_evaluation/run.sh
```

Full analysis order is in [docs/reproducibility.md](../docs/reproducibility.md).
