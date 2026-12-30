# Installation

Code and data are kept apart. Scripts resolve this repository as `CODE` and the
external data project as `DATA`.

```bash
export PHOSLOC_DATA=/path/to/PhosphoSite-Localization-Benchmark
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Expected data-root directories include `data/`, `tools/`, `results/` and
`Figure1_Individual_Plots/`.

## Core analysis environment

The `phosloc` environment is sufficient for preprocessing orchestration,
localization analysis, model fitting, evaluation and manuscript plotting.

| Environment | Python | Requirements | Use |
| --- | --- | --- | --- |
| `phosloc` | 3.9.18 | `requirements/phosloc.txt` | analysis, plotting, most adapters |

```bash
conda create -n phosloc python=3.9.18
conda activate phosloc
pip install -r requirements/phosloc.txt
```

The same environment can also be created from the repository file:

```bash
conda env create -f environment.yml
conda activate phosloc
```

## Full benchmark environments

The complete localization benchmark also uses four additional Python runtimes.
Create each environment and install the matching requirements file. GPU builds
of PyTorch and TensorFlow follow the local CUDA install.

| Environment | Python | Requirements | Use |
| --- | --- | --- | --- |
| `deepflr` | 3.8.3 | `requirements/deepflr.txt` | DeepFLR |
| `oktoberfest-benchmark` | 3.11.18 | `requirements/oktoberfest.txt` | Prosit-PTM / Oktoberfest |
| `phossight-tf` | 3.9.16 | `requirements/phossight-tf.txt` | AutoRT and PhosDetect |
| `phossight-pdeep-tf1` | 3.7.16 | `requirements/phossight-pdeep-tf1.txt` | pDeep3 and pDeep2 |

```bash
conda create -n deepflr python=3.8.3
conda activate deepflr
pip install -r requirements/deepflr.txt

conda create -n oktoberfest-benchmark python=3.11.18
conda activate oktoberfest-benchmark
pip install -r requirements/oktoberfest.txt

conda create -n phossight-tf python=3.9.16
conda activate phossight-tf
pip install -r requirements/phossight-tf.txt

conda create -n phossight-pdeep-tf1 python=3.7.16
conda activate phossight-pdeep-tf1
pip install -r requirements/phossight-pdeep-tf1.txt
```

Interpreter environment variables:

- `PHOSLOC_PYTHON`
- `DEEPFLR_PYTHON`
- `AUTORT_PYTHON`
- `PDEEP_PYTHON`
- `OKTOBERFEST_PYTHON`

Point each variable at the corresponding environment interpreter when it is
not the active `python`.

## R, Docker, .NET and Mono

DeepMS2 needs R with the packages in `requirements/deepms2-r.txt`. Install
them once, and set `RSCRIPT` if `Rscript` is not on `PATH`:

```bash
Rscript -e 'install.packages(c("readr", "XML"), repos="https://cloud.r-project.org")'
```

Several stages call Docker. The automatic catalog pulls FragPipe, Mono
6.12, Temurin, Temurin 8 and the .NET 8 SDK images. Docker calls use the
current user uid and gid.

The exact image tags are listed by `python scripts/download_tools.py --list`.
`python scripts/download_tools.py --download --only docker` pulls the catalog
images into the local Docker daemon.

AScorePro and PTMProphet need a local .NET SDK. PhosphoRS is executed with
Mono 6.12 through Docker. NativeThermo mapping also uses Mono.

```bash
dotnet --version
docker image inspect mono:6.12.0.182
```

MSFragger, Percolator, AScorePro, PTMProphet, phosphoRS and LuciPHOr2 are
read from the data root after download or manual placement. MSFragger needs
`MSFRAGGER_KEY`.

## Download third-party tools

```bash
python scripts/download_tools.py --list
python scripts/download_tools.py --download
```

`--dest` overrides `PHOSLOC_DATA`. `--force` replaces existing tool trees.
Fetch tools before model weights, because the weight script writes into the
same `tools/` directories.

The automatic catalog pins DeepFLR `fda23f9`, PhosSight `9e58d1a`, DeepDIA
`c5ad2aa`, DeepMS2-phospho `8556f0f`, pDeep2 `6b40cae`, Oktoberfest `3e0ddcc`,
MPToolkit `d0991bc`, Philosopher `4067955`, phosphoRS-cli `a97455b`,
ThermoRawFileParser 1.4.5 and LuciPHOr2 2.1.

## Manually prepared software and authorization files

Three items stay manual:

- Andromeda source from MaxQuant, placed at `tools/Andromeda/code_andromeda`
  with `Ms/` and `Utils/`.
- `IMP.PhosphoRS.dll` from `https://ms.imp.ac.at/phosphors.html`, placed at
  `data/PhosSight/tools/phosphors-mono/IMP.PhosphoRS.dll`.
- an MSFragger license key, exported as `MSFRAGGER_KEY`.

These files and keys stay in the local data root or the local shell
environment. They are not stored in this repository.

## Build AScorePro and PTMProphet

```bash
DOTNET_BIN=/path/to/dotnet bash scripts/build_ascorepro.sh
bash scripts/build_ptmprophet.sh
```

AScorePro is built from MPToolkit commit
`d0991bc8837485500126ad963c61f868e180820d` plus
`adapters/ascorepro/benchmark_patch/ascorepro-benchmark-v1.patch`.

## Download datasets and weights

```bash
python scripts/download_datasets_and_weights.py --list
python scripts/download_datasets_and_weights.py --download
```

The catalog covers the nine manuscript datasets plus the public supplements
those pipelines read. After download, archives are unpacked into the data root
and checksums are written at the data root.
