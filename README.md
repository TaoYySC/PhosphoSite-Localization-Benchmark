# PhosphoSite Localization Benchmark

Reproducible analysis and plotting code for a phosphosite localization benchmark.
Shared helpers live in `src/phosloc/`. Tool adapters live in `adapters/`. Stage
scripts live in `pipelines/`. Figure drawing lives in `pipelines/figures/`.

Code and data are kept apart. Scripts resolve the repository as `CODE` and the
external data project as `DATA`.

## Layout

```
adapters/                 localization-tool adapters
pipelines/prepare_data/   search, conversion, and frozen candidate packages
pipelines/run_localizers/ method runs and campaign repairs
pipelines/figure1/        Figure 1 analysis
pipelines/figure2/        Figure 2 analysis
pipelines/figure3/        Figure 3 analysis
pipelines/figure4/        Figure 4 analysis
pipelines/figure5/        Figure 5 analysis
pipelines/figures/        panel drawing, assembly, and QA
scripts/                  dataset, weight, and third-party tool download
src/phosloc/              shared localization, scoring, and path helpers
requirements/             pinned packages for each runtime
```

Synthetic DDA run lists are the YAML files under
`pipelines/prepare_data/synthetic_dda/datasets/`. Frozen search parameters
are in `configs/primary_msfragger.params`. Design, validation, and mapping
tables are generated into the data root.

## Data root

Set `PHOSLOC_DATA` to the data project that holds spectra, third-party tools,
model weights, and results. If the variable is unset, the scripts look for a
nearby directory that contains `results/` and either `tools/` or
`Figure1_Individual_Plots/`.

```bash
export PHOSLOC_DATA=/path/to/PhosphoSite-Localization-Benchmark
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Expected data-root directories include:

- `data/` deposited raw files and converted spectra
- `tools/` DeepFLR, PhosSight, DeepDIA, DeepMS2-phospho, Andromeda, pDeep2, Oktoberfest
- `results/` frozen inputs, method outputs, and analysis tables
- `Figure1_Individual_Plots/` source panels used by the drawing scripts

Spectra, tools, weights, and result tables stay outside this repository.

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
conda create -n phosloc python=3.9.18
conda activate phosloc
pip install -r requirements/phosloc.txt
```

Repeat the same pattern for the other four environments. GPU builds of PyTorch
and TensorFlow follow the local CUDA install.

Interpreter environment variables:

- `PHOSLOC_PYTHON`
- `DEEPFLR_PYTHON`
- `AUTORT_PYTHON`
- `PDEEP_PYTHON`
- `OKTOBERFEST_PYTHON`

DeepMS2 also needs R with the packages in `requirements/deepms2-r.txt`, and
`RSCRIPT` if `Rscript` is not on `PATH`.

Several stages call Docker images, `dotnet`, MSFragger, Percolator, AScorePro,
PTMProphet, phosphoRS, and LuciPHOr2 from the data root. MSFragger needs
`MSFRAGGER_KEY`.

## Download third-party tools

List the tool catalog without downloading:

```bash
python scripts/download_tools.py --list
```

Fetch code, binaries, and Docker images into the data root:

```bash
python scripts/download_tools.py --download
python scripts/download_tools.py --download --only code
python scripts/download_tools.py --download --only binary
python scripts/download_tools.py --download --only docker
```

`--dest` overrides `PHOSLOC_DATA`. `--force` replaces existing tool trees.
Fetch tools before model weights, because the weight script writes into the
same `tools/` directories.

The automatic catalog pins DeepFLR `fda23f9`, PhosSight `9e58d1a`, DeepDIA
`c5ad2aa`, DeepMS2-phospho `8556f0f`, pDeep2 `6b40cae`, Oktoberfest `3e0ddcc`,
MPToolkit `d0991bc`, Philosopher `4067955`, phosphoRS-cli `a97455b`,
ThermoRawFileParser 1.4.5, and LuciPHOr2 2.1. Docker images are FragPipe 24,
`mono:6.12.0.182`, Eclipse Temurin, Temurin 8 JRE, and the .NET 8 SDK.

Three items stay manual:

- Andromeda source from MaxQuant, placed at `tools/Andromeda/code_andromeda`
  with `Ms/` and `Utils/`. `adapters/andromeda/build.py` copies that source
  into an isolated runtime together with `Program.cs`, `Headless.cs`, and
  `Localize.csproj`.
- `IMP.PhosphoRS.dll` from `https://ms.imp.ac.at/phosphors.html`
- an MSFragger license key, exported as `MSFRAGGER_KEY`

## Install MSFragger, AScorePro, and PTMProphet

MSFragger 4.2 and Percolator 3.7.1 run inside the pinned FragPipe image.
`pipelines/prepare_data/synthetic_dda/run_msfragger.sh` uses the in-image paths
`/usr/local/share/msfragger-4.2-0/MSFragger-4.2/MSFragger-4.2.jar` and
`/usr/local/share/fragpipe-24.0-0/tools/percolator_3_7_1/linux/percolator`.
Override them with `MSFRAGGER_JAR` and `PERCOLATOR_BIN` when needed. Pull the
image with `python scripts/download_tools.py --download --only docker`, then
point `MSFRAGGER_KEY` at the license file.

AScorePro is built from MPToolkit commit
`d0991bc8837485500126ad963c61f868e180820d` plus
`adapters/ascorepro/benchmark_patch/ascorepro-benchmark-v1.patch`. The patch
keeps the upstream checkout unchanged and writes the candidate-level DLL used
by the pipelines:

```bash
DOTNET_BIN=/path/to/dotnet bash scripts/build_ascorepro.sh
```

The build output is `results/AScorePro/benchmark_patched/build/AScorePro.dll`.
If `DOTNET_BIN` is unset, the script uses a local `dotnet` or the .NET 8 SDK
image.

PTMProphetParser is restored from Philosopher `v5.1.1`
(`40679550080261102e28d91cab37b7e461640287`):

```bash
bash scripts/build_ptmprophet.sh
```

The script extracts `lib/ext/ptmprophet/unix/bindata.go.zip` and writes
`results/PTMProphet/reproduction/build/PTMProphetParser`. The restored binary
is TPP 6.2.0 Nacreous.

phosphoRS uses `data/PhosSight/tools/phosphors-mono/phosphoRS-mono.exe` under
`mono:6.12.0.182`. Place `IMP.PhosphoRS.dll`, `phosphoRS-mono.exe`,
`Newtonsoft.Json.dll`, and `System.CommandLine.dll` in that directory after
obtaining the IMP library.

## Download datasets and weights

List the catalog without downloading:

```bash
python scripts/download_datasets_and_weights.py --list
```

Download into the data root:

```bash
python scripts/download_datasets_and_weights.py --download
python scripts/download_datasets_and_weights.py --download --only datasets
python scripts/download_datasets_and_weights.py --download --only weights
```

`--dest` overrides `PHOSLOC_DATA`. `--force` re-downloads existing files.
`--write-manifests` rebuilds repository inventories and checksums in the data
root without downloading.

The catalog covers PXD000138, PXD031171, PXD023665, PXD000759, PXD004573,
PXD006722, PXD007058, PXD008707, PXD013210, PXD014525, and PXD028601, plus
the public supplements those pipelines read: search XML, SDRF, publisher
workbooks, MaxQuant archives, PXD032908 Comet PIN files, and iProX search
results. After download, archives are unpacked into the data root, PRIDE and
iProX inventories are written under `data/<accession>/metadata/`, and
`download_checksums.tsv` is written at the data root. Weights for DeepFLR,
PhosDetect, AutoRT `05ef014`, pDeep3, DeepDIA, and pDeep2 are fetched from
the same pinned commits.
Prosit-PTM currently requests spectra from Koina rather than local weights.
The PXD014525 manufacturer catalog is fetched from the JPT SPT peptide list.

## Synthetic design and validation tables

List the tables and generator commands:

```bash
python scripts/stage_synthetic_references.py --list
python scripts/stage_synthetic_references.py --stage
```

`--stage` copies `configs/primary_msfragger.params` to
`results/PXD000138/formal/unified_search/config/` in the data root.
`run_dataset.sh` stages the same parameter file before the Phase 1 gate.

Rebuild design, validation, and mapping tables in the data root:

```bash
python pipelines/mapping_validation/build_mapping_evidence.py
```

The generator reads public source files and writes Phase 1 / mapping tables
under the data root. Those tables are not stored in this repository.

## Main entries

Prepare synthetic DDA packages:

```bash
pipelines/prepare_data/synthetic_dda/run_dataset.sh PXD000759
```

Run the nine-method campaign on frozen inputs:

```bash
pipelines/run_localizers/run_nine_tools.sh
python pipelines/run_localizers/run_unified_rerun.py
```

Redraw Figure 1–5:

```bash
python pipelines/figures/run_all.py
```

Strict localization accuracy counts a call as correct only when the unique top
candidate matches the reference site. Tied calls stay in the denominator and
count as incorrect.

## License

See `LICENSE`. Third-party tools keep their own licenses.
