# Phosphosite Localization Benchmark

## Overview

Phosphosite localization assigns a phosphorylation event to a specific serine, threonine or tyrosine residue from tandem mass spectra. This repository provides the analysis code for a systematic evaluation of ten localization methods on public synthetic reference datasets and one biological phosphoproteomic dataset. The code covers data download and preprocessing, method execution, diagnostic fragment analysis, evidence expansion, candidate reranking, external evaluation and manuscript figure generation.

Spectra, third-party tools, model weights and all computed tables remain under the external data root `PHOSLOC_DATA`. This repository stores only source code, configuration and documentation.

## Evaluated Methods

| Method | Scoring principle | Source |
| --- | --- | --- |
| PhosphoRS | Binomial probability | [Software](https://ms.imp.ac.at/phosphors.html), [paper](https://doi.org/10.1021/pr200611n) |
| AScorePro | Binomial scoring | [MPToolkit](https://github.com/gygilab/MPToolkit), [paper](https://doi.org/10.1038/s41592-022-01638-5) |
| PTMProphet | Bayesian probability | [Software](http://www.tppms.org/tools/ptm/), [paper](https://doi.org/10.1021/acs.jproteome.9b00205) |
| LuciPHOr2 | Likelihood ratio | [Software](https://luciphor2.sourceforge.net/), [paper](https://doi.org/10.1093/bioinformatics/btu788) |
| MaxQuant | Andromeda scoring | [Software](https://www.maxquant.org/), [paper](https://doi.org/10.1021/pr101065j) |
| DeepFLR | Predicted spectral similarity | [Software](https://github.com/lmsac/DeepFLR), [paper](https://doi.org/10.1038/s41467-023-38035-1) |
| DeepMS2-phospho | Spectral dot product | [Software](https://github.com/lmsac/DeepMS2-phospho), [paper](https://doi.org/10.1021/acs.jproteome.0c00580) |
| DeepRescore2 | Evidence integration | [Software](https://github.com/bzhanglab/DeepRescore2), [paper](https://doi.org/10.1016/j.mcpro.2023.100707) |
| PhosSight | Evidence integration | [Software](https://github.com/YiCITI/PhosSight), [paper](https://doi.org/10.1002/advs.75856) |
| Prosit-PTM | Feature-based rescoring | [Oktoberfest](https://github.com/wilhelm-lab/oktoberfest), [paper](https://doi.org/10.1038/s41592-026-03392-4) |

Implementation notes and evaluated settings are in [docs/methods.md](docs/methods.md).

## Datasets

### Primary reference datasets

| Dataset | Source |
| --- | --- |
| PXD000138 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD000138) |
| PXD031171 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD031171) |

### Additional reference datasets

| Dataset | Source |
| --- | --- |
| PXD007058 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD007058) |
| PXD014525 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD014525) |
| PXD028601 | [ProteomeXchange](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD028601) |
| PXD008707 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD008707) |
| PXD013210 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD013210) |
| PXD000759 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD000759) |

PXD000759 corroboration files are taken from [PXD032908](https://www.ebi.ac.uk/pride/archive/projects/PXD032908).

### Biological dataset

| Dataset | Source |
| --- | --- |
| PXD023665 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD023665) |

Dataset eligibility and instrument details are in [docs/datasets.md](docs/datasets.md).

## Repository Structure

| Directory | Purpose |
| --- | --- |
| `src/phosloc/` | Core phosphopeptide, fragment and integration algorithms |
| `adapters/` | Wrappers and patches for the third-party localization methods |
| `pipelines/` | Preprocessing, localization, analysis, evaluation and plotting code |
| `scripts/` | Download, build and ordered run entry points |
| `configs/` | Dataset run lists, method rules and search parameters |
| `requirements/` | Per-environment Python and R dependency lists |
| `docs/` | Installation, methods, datasets and reproducibility notes |
| `manuscript/` | Analysis-specific redraw commands and panel index |
| `examples/` | Parser example that uses in-code simulated notation |
| `tests/` | Syntax, import, configuration, path and simulated-input tests |
| `data/` | Pointer to the external data root |

## Installation

Create the core analysis environment and point the scripts at the external data root:

```bash
conda env create -f environment.yml
conda activate phosloc
export PHOSLOC_DATA=/path/to/data-root
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

The full benchmark also needs the DeepFLR, Oktoberfest, PhosSight and pDeep environments, plus R, Docker, .NET and Mono. Create commands, third-party dependencies and manually prepared files are listed in [docs/installation.md](docs/installation.md).

## Quick Start

The parser example needs only the core environment:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python examples/run_quickstart.py
```

It constructs phosphopeptide strings in code and prints the parsed sequence, sites and validity flag.

## Running the Benchmark

```bash
bash scripts/download_data/download.sh
bash scripts/run_benchmark/run.sh prepare
bash scripts/run_benchmark/run.sh localize
bash scripts/run_prosit/run.sh all
bash scripts/run_benchmark/run.sh merge
bash scripts/run_expansion/run.sh
bash scripts/run_evaluation/run.sh
python pipelines/figures/run_all.py
```

The ordered stages are:

1. Data and third-party tool download
2. Data preprocessing and localization-input assembly
3. Nine native localization methods
4. Independent Prosit-PTM run and fixed-cohort evaluation
5. Nine-method table assembly and merge of the ten method results
6. Original localization performance
7. Diagnostic information analysis and expansion
8. Model training and candidate reranking
9. Additional-dataset and biological-dataset evaluation
10. Manuscript figure generation

Steps 5 and 6 are both executed by `bash scripts/run_benchmark/run.sh merge`. Steps 8 and 9 are executed by `bash scripts/run_evaluation/run.sh`. All commands write only to `PHOSLOC_DATA`. The detailed stage notes are in [docs/reproducibility.md](docs/reproducibility.md).

## Reproducing the Manuscript Figures

Each directory is named by the analysis.

| Analysis | Directory | Paper figure |
| --- | --- | --- |
| Localization benchmark | [localization_benchmark](manuscript/localization_benchmark/README.md) | Figure 1 |
| Diagnostic evidence | [diagnostic_evidence](manuscript/diagnostic_evidence/README.md) | Figure 2 |
| Evidence recovery | [evidence_recovery](manuscript/evidence_recovery/README.md) | Figure 3 |
| Evidence integration | [evidence_integration](manuscript/evidence_integration/README.md) | Figure 4 |
| External evaluation | [external_evaluation](manuscript/external_evaluation/README.md) | Figure 5 |
| Supporting panels | [supplementary_figures](manuscript/supplementary_figures/README.md) | Supplementary Figures |
| Summary tables | [supplementary_tables](manuscript/supplementary_tables/README.md) | Supplementary Tables |

Redraw one analysis from frozen tables under `PHOSLOC_DATA`:

```bash
bash manuscript/localization_benchmark/run.sh
bash manuscript/diagnostic_evidence/run.sh
bash manuscript/evidence_recovery/run.sh
bash manuscript/evidence_integration/run.sh
bash manuscript/external_evaluation/run.sh
```

Redraw every panel with `python pipelines/figures/run_all.py`. Analysis-specific inputs and commands are indexed in [manuscript/README.md](manuscript/README.md).

## Data Availability

Public RAW files remain at PRIDE or iProX. Intermediate tables, predicted spectra, model weights and generated figures stay in `PHOSLOC_DATA`. See [docs/data_availability.md](docs/data_availability.md).

## Citation

Citation metadata are in [CITATION.cff](CITATION.cff). A paper citation and DOI will be added after publication.

## License

This repository is released under the MIT License; see [LICENSE](LICENSE). Third-party tools keep their original licenses.

## Contact

Please open a [GitHub issue](https://github.com/TaoYySC/PhosphoSite-Localization-Benchmark/issues) for questions about the code or reproduction procedure.
