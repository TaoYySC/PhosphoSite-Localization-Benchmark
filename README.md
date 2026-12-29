# Phosphosite Localization Benchmark

Benchmarking ten phosphosite localization methods and investigating expanded diagnostic fragment evidence.

## Overview

This repository contains the analysis code for a systematic benchmark of ten phosphosite localization methods. The study uses two primary reference datasets, six additional reference datasets and one biological phosphoproteomic dataset. It then characterizes diagnostic fragment evidence and evaluates whether expanded theoretical and predicted fragment information improves localization.

## Methods and datasets

The ten methods are PhosphoRS, AScorePro, PTMProphet, LuciPHOr2, MaxQuant, DeepFLR, DeepMS2-phospho, DeepRescore2, PhosSight and Prosit-PTM. Method sources and evaluated settings are in [docs/methods.md](docs/methods.md).

| Category | Datasets |
| --- | --- |
| Primary | [PXD000138](https://www.ebi.ac.uk/pride/archive/projects/PXD000138), [PXD031171](https://www.ebi.ac.uk/pride/archive/projects/PXD031171) |
| Additional | [PXD007058](https://www.ebi.ac.uk/pride/archive/projects/PXD007058), [PXD014525](https://www.ebi.ac.uk/pride/archive/projects/PXD014525), [PXD028601](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD028601), [PXD008707](https://www.ebi.ac.uk/pride/archive/projects/PXD008707), [PXD013210](https://www.ebi.ac.uk/pride/archive/projects/PXD013210), [PXD000759](https://www.ebi.ac.uk/pride/archive/projects/PXD000759) |
| Biological | [PXD023665](https://www.ebi.ac.uk/pride/archive/projects/PXD023665) |

Dataset details are in [docs/datasets.md](docs/datasets.md).

## Setup

```bash
conda env create -f environment.yml
conda activate phosloc
export PHOSLOC_DATA=/path/to/data-root
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Spectra, third-party tools, model weights and result tables stay in `PHOSLOC_DATA`. Full environment and download notes are in [docs/installation.md](docs/installation.md).

## Run

```bash
bash scripts/download_data/download.sh
bash scripts/run_benchmark/run.sh prepare
bash scripts/run_benchmark/run.sh localize
bash scripts/run_expansion/run.sh
bash scripts/run_evaluation/run.sh
```

These commands write only to the data root. The ordered explanation is in [docs/reproducibility.md](docs/reproducibility.md). Analysis-specific redraw commands are under [manuscript/](manuscript/README.md).

A parser check that does not need the data root:

```bash
python examples/run_quickstart.py
```

## Data, citation and license

Public RAW files remain at PRIDE or iProX. See [docs/data_availability.md](docs/data_availability.md). Citation metadata are in [CITATION.cff](CITATION.cff). A paper citation will be added after publication. This repository is released under the MIT License; see [LICENSE](LICENSE). Third-party tools keep their original licenses. Contact: [GitHub issues](https://github.com/TaoYySC/PhosphoSite-Localization-Benchmark/issues).
