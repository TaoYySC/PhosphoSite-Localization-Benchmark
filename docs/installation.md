# Installation

Code and data are kept apart. Scripts resolve this repository as `CODE` and the
external data project as `DATA`.

```bash
export PHOSLOC_DATA=/path/to/PhosphoSite-Localization-Benchmark
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Expected data-root directories include `data/`, `tools/`, `results/` and
`Figure1_Individual_Plots/`.

## Environments

Five Python runtimes are used:

| Environment | Python | Requirements | Typical use |
| --- | --- | --- | --- |
| `phosloc` | 3.9.18 | `requirements/phosloc.txt` | analysis, plotting, most adapters |
| `deepflr` | 3.8.3 | `requirements/deepflr.txt` | DeepFLR |
| `oktoberfest-benchmark` | 3.11.18 | `requirements/oktoberfest.txt` | Prosit-PTM / Oktoberfest |
| `phossight-tf` | 3.9.16 | `requirements/phossight-tf.txt` | AutoRT and PhosDetect |
| `phossight-pdeep-tf1` | 3.7.16 | `requirements/phossight-pdeep-tf1.txt` | pDeep3 and pDeep2 |

```bash
conda env create -f environment.yml
conda activate phosloc
```

Create the other environments with `conda create -n <name> python=<version>`
and the matching requirements file. GPU builds of PyTorch and TensorFlow follow
the local CUDA install.

Interpreter environment variables:

- `PHOSLOC_PYTHON`
- `DEEPFLR_PYTHON`
- `AUTORT_PYTHON`
- `PDEEP_PYTHON`
- `OKTOBERFEST_PYTHON`

DeepMS2 also needs R with the packages in `requirements/deepms2-r.txt`, and
`RSCRIPT` if `Rscript` is not on `PATH`.

Several stages call Docker images, `dotnet`, MSFragger, Percolator, AScorePro,
PTMProphet, phosphoRS and LuciPHOr2 from the data root. MSFragger needs
`MSFRAGGER_KEY`. Docker calls use the current user uid and gid.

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

Three items stay manual:

- Andromeda source from MaxQuant, placed at `tools/Andromeda/code_andromeda`
  with `Ms/` and `Utils/`.
- `IMP.PhosphoRS.dll` from `https://ms.imp.ac.at/phosphors.html`
- an MSFragger license key, exported as `MSFRAGGER_KEY`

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
