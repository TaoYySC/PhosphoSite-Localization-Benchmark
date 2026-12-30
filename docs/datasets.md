# Datasets

The manuscript uses two primary reference datasets, six additional reference
datasets and one biological phosphoproteomic dataset. Eligibility always
requires a singly phosphorylated peptide with at least two candidate STY sites.
Search-engine localization is not used as truth. Cohort construction follows
the eligibility rules below; numerical cohort sizes are written only under
`PHOSLOC_DATA`.

## Primary reference datasets

| Dataset | Sample | Instrument | Fragmentation | Repository |
| --- | --- | --- | --- | --- |
| PXD000138 | Synthetic phosphopeptide library | LTQ Orbitrap Velos | HCD | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD000138) |
| PXD031171 | iSPI phosphoserine library, label-free runs | Orbitrap Eclipse | HCD | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD031171) |

PXD000138 identifications are generated with MSFragger and Percolator at
global PSM q < 0.01. Truth comes from the published seed-library design.
Recorded precursor charges 2+ and 3+ are searched.
PXD031171 uses the published Comet identifications at the study 1% PSM FDR.
Truth comes from the designed phosphoserine position in the iSPI library.
Retained peptides have length 7-30 and precursor charges 2-6.

## Additional reference datasets

| Dataset | Sample | Instrument | Fragmentation | Repository |
| --- | --- | --- | --- | --- |
| PXD007058 | Synthetic phosphopeptide pools | Orbitrap Fusion | HCD | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD007058) |
| PXD014525 | PhosTest spike-ins in yeast | Q Exactive HF-X | HCD | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD014525) |
| PXD028601 | Synthetic phosphopeptide standards | Q Exactive HF | HCD | [ProteomeXchange](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD028601) |
| PXD008707 | Genetically encoded pSer peptides | Q Exactive Plus | HCD | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD008707) |
| PXD013210 | Synthetic phosphopeptide pools | TripleTOF 5600+ | Q-TOF CID | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD013210) |
| PXD000759 | Direct synthetic library injections | LTQ Orbitrap Elite | Ion-trap CID | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD000759) |

These six datasets use the unified eligibility rule: one phosphorylation,
length 7-30, charge 2-6 and at least two candidate STY sites. PXD000759
also reads PXD032908 Comet PIN files as corroboration. PXD028601 is hosted by
iProX.

## Biological dataset

| Dataset | Sample | Instrument | Fragmentation | Repository |
| --- | --- | --- | --- | --- |
| PXD023665 | U2OS TiO2 phosphoproteome | Q Exactive HF | HCD | [PRIDE](https://www.ebi.ac.uk/pride/archive/projects/PXD023665) |

PXD023665 has no independent localization truth. Published MaxQuant
identifications are filtered to singly phosphorylated candidate PSMs with
Andromeda score >= 40 and delta score >= 6. The biological analysis reports
accepted site counts.

## Download and mapping

```bash
python scripts/download_datasets_and_weights.py --download --only datasets
python pipelines/mapping_validation/build_mapping_evidence.py
```

Run lists for the additional synthetic datasets are the YAML files in
`configs/datasets/`. Design and mapping tables are written into the data root.
