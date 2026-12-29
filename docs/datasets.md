# Datasets

The manuscript uses two primary reference datasets, six additional reference
datasets and one biological phosphoproteomic dataset. Eligibility always
requires a singly phosphorylated peptide with at least two candidate STY sites.
Search-engine localization is not used as truth.

## Primary reference datasets

| Dataset | Sample | Instrument | Fragmentation | Input PSMs | Repository |
| --- | --- | --- | --- | --- | --- |
| PXD000138 | Synthetic phosphopeptide library, 93 RAW files used | LTQ Orbitrap Velos | HCD, NCE 40 | 66,945 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD000138) |
| PXD031171 | iSPI phosphoserine library, 3 label-free RAW files | Orbitrap Eclipse | HCD, NCE 30 | 31,928 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD031171) |

PXD000138 identifications were generated with MSFragger 4.2 and Percolator at
global PSM q < 0.01. Truth comes from the published seed-library design.
PXD031171 uses the published Comet identifications at the study 1% PSM FDR.
Truth comes from the designed phosphoserine position in the iSPI library.
The primary search and localization cohort uses charge 2-3 for PXD000138 and
charge 2-6 for PXD031171.

## Additional reference datasets

| Dataset | Sample | Instrument | Fragmentation | Input PSMs | Repository |
| --- | --- | --- | --- | --- | --- |
| PXD007058 | Synthetic phosphopeptide pools, 10 HCD RAW files | Orbitrap Fusion | HCD, NCE 32 | 1,046 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD007058) |
| PXD014525 | PhosTest spike-ins in yeast, 12 RAW files | Q Exactive HF-X | HCD, NCE 28 | 316 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD014525) |
| PXD028601 | Seven synthetic phosphopeptide standards, 1 RAW file | Q Exactive HF | HCD, recorded 27.33 | 229 | [ProteomeXchange](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD028601) |
| PXD008707 | Genetically encoded pSer peptides, 41 RAW files | Q Exactive Plus | HCD, NCE 27 | 2,309 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD008707) |
| PXD013210 | Synthetic phosphopeptide pools, 1 mzML run | TripleTOF 5600+ | Q-TOF CID, rolling CE | 1,121 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD013210) |
| PXD000759 | Direct synthetic library injections, 57 RAW files with eligible PSMs | LTQ Orbitrap Elite | Ion-trap CID, CE 35 | 2,587 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD000759) |

These six datasets use the unified eligibility rule: one phosphorylation,
length 7-30, charge 2-6 and at least two candidate STY sites. PXD000759 Phase 1
also reads PXD032908 Comet PIN files as corroboration. PXD028601 is hosted by
iProX (`IPX0003513000`).

## Biological dataset

| Dataset | Sample | Instrument | Fragmentation | Input PSMs | Repository |
| --- | --- | --- | --- | --- | --- |
| PXD023665 | U2OS TiO2 phosphoproteome, 12 RAW files | Q Exactive HF | HCD, NCE 26 | 79,867 | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD023665) |

PXD023665 has no independent localization truth. Published MaxQuant
identifications are filtered to singly phosphorylated candidate PSMs with
Andromeda score >= 40 and delta score >= 6. Figure 5D reports accepted site
counts, not false localization rates.

## Download and mapping

```bash
python scripts/download_datasets_and_weights.py --download --only datasets
python pipelines/mapping_validation/build_mapping_evidence.py
```

Run lists for the additional synthetic datasets are the YAML files in
`configs/datasets/`. Design and mapping tables are written into the data root.
