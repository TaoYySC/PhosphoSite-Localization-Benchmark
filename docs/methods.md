# Evaluated methods

The benchmark compares ten localization methods on a shared candidate set.
A call is correct only when the unique top candidate matches the reference
site. Tied top scores stay in the denominator and count as incorrect.

| Method | Evaluated implementation | Main settings |
| --- | --- | --- |
| PhosphoRS | Original `IMP.PhosphoRS.dll` 3.1 through phosphoRS-mono under Mono 6.12 | 0.02 Da; neutral-loss scoring off; max 200 isoforms |
| AScorePro | Original MPToolkit AScorePro plus a benchmark I/O patch | MOB scoring; 0.3 Da; neutral-loss b/y ions |
| PTMProphet | PTMProphetParser restored from Philosopher v5.1.1 / TPP 6.2.0 | `EM=2`; `MINPROB=0`; STY phospho |
| LuciPHOr2 | Original Java release `luciphor2_1.jar` | HCD algorithm; 0.02 Da |
| MaxQuant | Headless rebuild of Andromeda `Pscore`; scoring formula unchanged | 20 ppm; top 10 peaks per 100 Th |
| DeepFLR | Official checkpoint with a project adapter | Cosine similarity on the 36-channel schema |
| DeepMS2-phospho | Official R matching pipeline with DeepDIA or pDeep2 predictions | Dot product; 50 ppm |
| DeepRescore2 | Official relocalization formula with frozen pretrained AutoRT and pDeep3 | No experiment-specific fine-tuning or Percolator rescoring |
| PhosSight | Official AutoRT, pDeep3 and PhosDetect components, frozen | No experiment-specific fine-tuning or Percolator rescoring |
| Prosit-PTM | Paper-native Oktoberfest snapshot `3e0ddcc` with Prosit 22PTM | Figure 1 uses `loc_prob`; Figures 4 and 5 use the Percolator localization score |

## Original software and reproduced implementations

Original software was used for PhosphoRS, AScorePro, PTMProphet and LuciPHOr2.
AScorePro needed a candidate-level output patch. MaxQuant was not run through
the MaxQuant desktop pipeline; localization used Andromeda source with a
headless adapter. DeepFLR and DeepMS2-phospho used the released models and
matching code, with adapters that write the shared candidate tables.
DeepRescore2 and PhosSight were evaluated with frozen pretrained components
rather than the original experiment-specific fine-tuning workflows. Prosit-PTM
used the paper Oktoberfest snapshot and Koina-hosted Prosit 22PTM models.

## Shared evaluation rule

Strict localization accuracy is defined in
`configs/analysis/strict_localization.yaml`. Figure 1 confidence uses the
native method margin or score listed in the manuscript tables. Figure 4 and
Figure 5 integrate theoretical evidence (`T`), predicted evidence (`P`) or
both (`TP`) with the original method score.

Method identities and resource links are also stored in
`configs/methods/methods.yaml`.
