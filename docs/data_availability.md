# Data availability

| Content | This repository | Data root or public archive |
| --- | --- | --- |
| Core algorithm code | Yes | Optional archival copy |
| Preprocessing, analysis and plotting scripts | Yes | Optional archival copy |
| Configuration files | Yes | Optional archival copy |
| In-code parser example | Yes | Optional |
| Manuscript summary tables | No | Data root; archive with the paper |
| Original RAW files | No | PRIDE or iProX |
| Complete candidate score matrices | No | Data root |
| Large predicted spectral libraries | No | Data root |
| Model weights | No | Original model repositories, subject to license |
| Intermediate tables needed to redraw figures | No | Data root |
| Historical failed experiments and debug logs | No | Local development tree |
| Third-party commercial software | No | Official download pages |

## Public source data

- [PXD000138](https://www.ebi.ac.uk/pride/archive/projects/PXD000138)
- [PXD031171](https://www.ebi.ac.uk/pride/archive/projects/PXD031171)
- [PXD007058](https://www.ebi.ac.uk/pride/archive/projects/PXD007058)
- [PXD014525](https://www.ebi.ac.uk/pride/archive/projects/PXD014525)
- [PXD028601](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD028601)
- [PXD008707](https://www.ebi.ac.uk/pride/archive/projects/PXD008707)
- [PXD013210](https://www.ebi.ac.uk/pride/archive/projects/PXD013210)
- [PXD000759](https://www.ebi.ac.uk/pride/archive/projects/PXD000759)
- [PXD023665](https://www.ebi.ac.uk/pride/archive/projects/PXD023665)
- [PXD032908](https://www.ebi.ac.uk/pride/archive/projects/PXD032908) Comet PIN files used as PXD000759 corroboration

## Redrawing from intermediate results

The plotting scripts read frozen tables under
`results/unified_strict_accuracy/` and write panels to
`Figure1_Individual_Plots/nature_methods_style/` in the data root. Those
tables are sufficient to regenerate the manuscript figures without repeating
spectrum conversion or method execution.

A public archival deposit of the intermediate tables can be added after the
manuscript is accepted. Until then, the tables remain in the local data root
used to produce the figures.
