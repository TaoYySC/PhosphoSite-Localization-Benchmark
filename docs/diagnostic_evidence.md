# Diagnostic fragment evidence

Diagnostic evidence is the fragment information that distinguishes competing
phosphosite candidates for the same peptide-spectrum match. The rules below
are implemented by `pipelines/diagnostic_evidence/` and `src/phosloc/`.

## Theoretical evidence

`src/phosloc/theoretical_core.py` enumerates phospho-isomers and theoretical
fragments, then counts ions that are unique to one candidate at the configured
mass tolerance. Baseline comparisons use intact b and y ions with charges 1+
and 2+ and no neutral losses. Candidate distinguishability uses Jaccard
similarity, diagnostic cleavage density and site-determining-ion counts.

## Experimental coverage

Observed peaks are matched to theoretical diagnostic ions within the
configured mass tolerance. Coverage is the fraction of theoretical
reference-side site-determining ions with an unambiguous peak match. The
selected reference-alternative pair is the pair with the fewest theoretical
site-determining ions. Baseline G1-G4 groups use that pair's theoretical
count and experimental coverage.

## Disagreement classes

A method votes only when it returns a unique top-ranked candidate. Tied calls
contribute no vote. Classes follow the ten-method vote thresholds in
`configs/analysis/methods.yaml`.

## Evidence expansion

The evidence-recovery and evidence-integration analyses expand the conventional
fragment representation in two ways:

- `T`: additional theoretical ions beyond the standard b/y ladder
- `P`: predicted-spectrum ions that support candidate discrimination
- `TP`: the combination of theoretical and predicted expansion

The expanded evidence is converted into candidate features and combined with
the original method score. Integration and held-out evaluation live in
`pipelines/evidence_integration/` and `src/phosloc/integration_*.py`.
