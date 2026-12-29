# Diagnostic fragment evidence

Diagnostic evidence is the fragment information that distinguishes competing
phosphosite candidates for the same peptide-spectrum match.

## Theoretical evidence

`src/phosloc/theoretical_core.py` enumerates phospho-isomers and theoretical
fragments, then counts ions that are unique to one candidate at the configured
mass tolerance. The diagnostic-evidence analysis uses these quantities to relate
localization disagreement to diagnostic fragment availability.

## Experimental coverage

Observed peaks are matched to theoretical diagnostic ions. Coverage describes
how much of the theoretically available diagnostic evidence is present in the
acquired spectrum.

## Evidence expansion

The evidence-recovery and evidence-integration analyses expand the conventional
fragment representation in two ways:

- `T`: additional theoretical ions beyond the standard b/y ladder
- `P`: predicted-spectrum ions that support candidate discrimination
- `TP`: the combination of theoretical and predicted expansion

The expanded evidence is converted into candidate features and combined with
the original method score. Integration and held-out evaluation live in
`pipelines/evidence_integration/` and `src/phosloc/integration_*.py`.
