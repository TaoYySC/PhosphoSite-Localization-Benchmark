# Methods

This page records the analysis rules implemented by the repository scripts.
Result tables, cohort sizes and numerical outcomes are written only under
`PHOSLOC_DATA`. Shared rule values are also stored in
`configs/analysis/methods.yaml`.

## Datasets and preprocessing

The benchmark uses two primary synthetic phosphopeptide datasets
(PXD000138 and PXD031171), six additional synthetic datasets, and one human
U2OS dataset (PXD023665). Dataset eligibility is described in
[datasets.md](datasets.md).

PXD000138 spectra are researched with MSFragger. Peptide-spectrum matches
with a global Percolator q-value below 0.01 are retained. Reference sites
come from the synthetic-library design of each run. The search uses
trypsin/P specificity, up to four missed cleavages, precursor tolerance
±5 ppm, fragment tolerance 0.02 Da, and variable methionine oxidation and
S/T/Y phosphorylation. Recorded precursor charges 2+ and 3+ are searched.

PXD031171 uses published rank-one Comet-LDA identifications accepted at the
study 1% PSM FDR threshold. Reference phosphoserine sites are assigned by
matching each peptide sequence to the iSPI design of the corresponding
subpool. Peptides of length 7-30, precursor charges 2+ to 6+, and methionine
oxidation as the only additional modification are retained.

Primary PSMs must be singly phosphorylated, have an unambiguous reference
site, and contain at least two candidate serine, threonine or tyrosine
residues. One positional isomer is enumerated per candidate residue.
Reference sites are withheld from localization scoring. Search-engine site
assignments are not used as truth.

Additional synthetic datasets use the same singly phosphorylated eligibility
rule, peptide length 7-30, precursor charge 2+ to 6+, and at least two
candidate S/T/Y residues. Reference-site assignment is dataset-specific.

U2OS identifications are imported from deposited MaxQuant output. The
highest-scoring PSM per spectrum is kept after reverse and contaminant
matches are removed. Score ties are broken by posterior error probability
and then by source record identifier. Retained peptides are singly
phosphorylated, have an Andromeda score of at least 40 and a delta score of
at least 6, length 7-30, precursor charge 2+ to 6+, and at least two
candidate S/T/Y residues. Cysteine-containing and N-terminally acetylated
peptides are excluded. Only methionine oxidation is allowed as an additional
modification. Independent reference sites are unavailable.

## Localization methods

Ten methods are evaluated on the same PSM set within each primary dataset:
PhosphoRS, AScorePro, PTMProphet, LuciPHOr2, MaxQuant, DeepFLR,
DeepMS2-phospho, DeepRescore2, PhosSight and Prosit-PTM.

A localization is correct only when the reference site is the unique
top-ranked candidate. Tied highest scores are unresolved and count as
incorrect. Tied calls remain in the denominator. The same criterion is used
for candidate reranking.

Localization calls are mapped to one-based peptide residue coordinates and
checked against the enumerated candidates. For Prosit-PTM, Figure 1 uses the
site reported by Oktoberfest under the unique-top criterion and ranks
confidence with `loc_prob`. Candidate reranking uses the Percolator
localization scores from the same Prosit-22PTM run.

Empirical false localization rate is the fraction of retained PSMs that fail
to uniquely localize the reference site, including unresolved ties. PSMs are
ranked within each method and dataset by the method-specific confidence
score. Entire equal-score groups are retained together. Retention is
calculated relative to the full benchmark input cohort of that dataset.

Peptide sites are defined by unmodified sequence and one-based residue
coordinate. Only unique top-ranked calls contribute predicted sites. When
several PSMs support the same site, the highest confidence is kept.
Precision, recall and F1 use the reference site set. Recall at a controlled
site-level false localization rate keeps equal-confidence sites together.

## Diagnostic information

A method contributes a site vote only when it returns a unique top-ranked
positional isomer. Tied calls contribute no vote. PSMs are classified by the
largest number of methods voting for the same isomer: full consensus,
dominant consensus, partial disagreement, or strong disagreement. The
thresholds are defined relative to the ten localization methods.

The reference isomer is compared with each alternative using theoretical b
and y fragments with charges 1+ and 2+ and no neutral losses. Candidate
distinguishability uses Jaccard similarity of theoretical fragment sets, the
fraction of backbone cleavages that generate diagnostic fragments, and the
number of site-determining ions. Jaccard similarity and cleavage density are
averaged across reference-alternative pairs. The minimum theoretical
site-determining-ion count is recorded.

Within each isomer, theoretical ions are retained only when their m/z differs
by more than 0.02 Da from every other theoretical ion of that isomer.
Jaccard identities group retained ions across charge states by cleavage
position, ion series, phosphate count and modification composition. A
site-determining ion must also differ by more than 0.02 Da from every
theoretical ion of the competing isomer. Site-determining ions are counted by
cleavage position and ion series.

Theoretical fragments are matched to experimental peaks within ±0.02 Da.
Peaks must have finite positive m/z and intensity. Intensities at identical
m/z values are summed. Peaks are assigned one-to-one in order of increasing
absolute mass error. Equal-error ambiguities and peaks compatible with both
isomers are excluded. Coverage is the fraction of theoretical reference-side
site-determining ions with an unambiguous peak match, and is undefined when
the theoretical count is zero.

For each PSM, the reference-alternative pair with the fewest theoretical
site-determining ions is selected. Ties use the lowest phosphorylated
residue coordinate. Baseline groups are:

- G1: 1-3 theoretical site-determining ions and coverage at most 20%
- G2: 1-3 theoretical site-determining ions and coverage above 20%
- G3: at least 4 theoretical site-determining ions and coverage at most 20%
- G4: at least 4 theoretical site-determining ions and coverage above 20%

Groups are assigned retrospectively from known reference sites for
stratified analysis. They are not supplied as scoring features.

Incorrect unique localizations are classified by experimental evidence for
the reported isomer and the reference isomer: no observed site-determining
ions, insufficient or ambiguous evidence, evidence supporting the reported
alternative, or evidence supporting the reference site.

Directional evidence uses peaks with absolute mass error at most 10 ppm and
intensity at least 0.1% of the spectrum total ion current. For each isomer,
the strongest qualifying peak per cleavage is kept and expressed as a
percentage of total ion current. A directional call requires the
higher-intensity isomer to have support from at least two cleavages, a
positive intensity margin, and at least twice the summed intensity of the
competing isomer. Within each dataset, five peptide-family folds calibrate
the minimum intensity margin. For each held-out fold, the smallest margin
from the configured grid that yields the required directional accuracy on
the other folds is applied. A stricter sensitivity analysis uses a threefold
intensity ratio and a margin of at least one percentage point of total ion
current.

## Fragment expansion

Fragment expansion is evaluated on primary PSMs in the partial or strong
disagreement classes. Starting from conventional intact b and y ions,
diagnostic information is expanded with theoretical fragment evidence (T),
prediction-derived fragment evidence (P), or both (TP).

T adds higher-charge b/y ions, a ions, and neutral losses of phosphoric
acid, water or ammonia according to the configured residue and charge rules.
P uses fragment mass support, prediction availability, and agreement between
predicted and observed intensities from DeepMS2, pDeep3 and DeepFLR at
conventional and additional fragment coordinates.

Added coordinates are matched within ±0.02 Da. Baseline assignments that
become compatible with both isomers are removed. Matches with the smallest
absolute mass error are preferred. Each peak is assigned at most once per
candidate pair, and each fragment annotation per isomer receives at most one
peak. Directional scoring of expanded evidence uses the same mass-error,
intensity, cleavage, margin and intensity-ratio rules as the baseline
directional analysis. Incidental matching is assessed by shifting only the
added coordinates and comparing new diagnostic assignments with the original
coordinates.

At the pair level, theoretical site-determining ions and experimental peak
assignments are recomputed under each expansion. Evidence is classified as
correct, incorrect or uncalled within each baseline evidence category.
Baseline G1-G4 assignments are retained. At the PSM level, a PSM is resolved
when one isomer directly defeats every alternative and the pairwise calls
contain no cycle. Newly correct and lost correct resolutions, net correct
gain, and the change in incorrect resolutions are recorded.

## Candidate reranking

For each candidate site, the original localization score is integrated with
T, P or TP features. A separate logistic regression model is fitted for each
dataset, localization method and feature combination. Candidates are
reranked within each PSM by the fitted scores.

The T model uses theoretical-fragment features and observed peak-support
measures. The P model uses predicted fragment mass support, prediction
availability, intensity-agreement features and observed peak-support
measures. Each model also includes the native candidate score. For
Prosit-PTM, the highest available Percolator localization score is used for
each candidate site.

Each feature is centered by subtracting its mean across candidates within
the same PSM and divided by the standard deviation estimated from the
training candidates. A scaling divisor of 1 is used when the training
standard deviation is below the configured floor. Models use L2-regularized
logistic regression with the configured regularization and iteration limit,
and the synthetic reference site as the positive candidate. Candidates are
ranked by the fitted linear score after the configured decimal rounding.

Two control models are also fitted. The native-score-only model uses the
original candidate score as its sole predictor. The evidence-only model uses
only the expanded diagnostic features of T, P or TP. The combined model uses
both the original score and the corresponding expanded features.

Reranking is evaluated on held-out PSMs with partial or strong disagreement
in baseline G2 and G3. PSMs from the same peptide family stay together
during partitioning. Peptide families are connected components linked by
shared unmodified sequences, spectrum identifiers, synthetic peptide
families or peptide entity identifiers within each dataset. Clusters are
assigned to development and held-out partitions by a deterministic hash with
a nominal 60:40 allocation. Models are fitted on the development folds named
in the analysis configuration. Combined T, P and TP models are compared with
the original tool calls on the same PSMs. Correctness again requires a
unique top-ranked reference site. Ablation compares the combined model with
each control model on the same evaluation PSMs, and records comparisons in
which the combined model outperforms both controls.

## Additional datasets and U2OS

Original, T, P and TP are evaluated on the six additional synthetic
datasets. Within each dataset, fivefold cross-validation keeps every PSM
from a peptide family in the same fold. Models are fitted on four folds and
used to score the fifth. Each strategy is compared with Original on the same
PSMs under the unique-top correctness rule. Dataset-level accuracy changes
are averaged with equal weight, and G2 and G3 are summarized separately.
Included PSMs have an unambiguous reference site, complete reranking
features, and valid localization outputs and candidate scores across the
compared methods.

U2OS reranking models are fitted on the pooled training PSMs from the two
primary synthetic datasets and applied to U2OS. For each tool, reranking is
restricted to PSMs that pass its Original acceptance rule. Peptide-level
calls are mapped to MaxQuant leading proteins, and distinct protein
phosphosites are counted. T, P and TP coverage is compared with Original
under each acceptance rule. The U2OS P and TP specifications omit the
prediction-availability indicators used in the synthetic analyses. U2OS
Prosit-PTM candidate scores use averaged Percolator weights from datasets
with successful fits.

Original acceptance rules are:

| Method | Original PSM acceptance rule |
| --- | --- |
| PhosphoRS | Unique top call and localization probability above 0.75 |
| AScorePro | Unique top call and peptide-level MOB score at least 19 |
| PTMProphet | Expected false localization rate of 1% or 5%, estimated as the cumulative mean of one minus the top-site probability among accepted PSMs |
| LuciPHOr2 | Native global false localization rate of 1% or 5% |
| MaxQuant | Unique top call and localization probability above 0.75 |
| DeepFLR | Adapted target-decoy false localization rate of 1% or 5% |
| DeepMS2-phospho | Unique top call among successfully scored PSMs |
| PhosSight | Unique top call and top score above 0.75 |
| DeepRescore2 | Successful prediction and localization probability above 0.75 |
| Prosit-PTM | Unique top call |

Each leading-protein accession and residue coordinate is counted once per
method, acceptance rule and strategy. Relative site-count changes use the
corresponding Original count as the denominator.

## Statistical analysis

Accuracy changes are assessed by paired comparisons of the same PSMs before
and after reranking. Confidence intervals are estimated by resampling
peptide families while keeping partitions and model predictions fixed.
Individual comparisons use the configured family-bootstrap replicate count.
Mean accuracy changes across the six additional datasets use the configured
equal-dataset bootstrap replicate count.

Statistical significance uses paired sign permutation tests at the peptide
family level. All sign combinations are enumerated when a comparison has at
most the configured family limit; otherwise the configured number of random
permutations is used. P values are adjusted with the Benjamini-Hochberg
procedure separately for the primary comparisons, the additional-dataset
comparisons and the ablation analyses. Ablation comparisons comprise
combined versus Original, combined versus native score only, combined versus
evidence only, evidence only versus Original, and native score only versus
Original. Adjusted P values below the configured significance level are
treated as statistically significant.

Primary peptide families are connected components of PSMs linked by shared
unmodified peptide sequences, spectrum identifiers, synthetic peptide
families or peptide entity identifiers within each dataset. Additional
reference datasets group PSMs that share the same unmodified peptide
sequence or synthetic peptide family. The same family assignments are used
for partitioning and statistical resampling within each analysis.
