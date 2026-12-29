# Core modules

Reusable computation lives in `src/phosloc/`.

| Research stage | Modules |
| --- | --- |
| Preprocessing helpers | `input_loading.py`, `notation.py`, `xlsx_workbook.py` |
| Localization support | `matching.py`, `models.py`, `predictors.py` |
| Diagnostic evidence | `theoretical_core.py`, `evidence.py`, `information_core.py` |
| Evidence expansion | `fragment_variants.py`, `integration_features.py`, `integration_prediction_kernel.py` |
| Reranking and integration | `integration_base.py`, `integration_common.py` |
| Evaluation and statistics | used by `pipelines/localization_benchmark` to `pipelines/external_evaluation` |

Method-specific execution remains in `adapters/`. Analysis entries remain in
`pipelines/` and `scripts/`.
