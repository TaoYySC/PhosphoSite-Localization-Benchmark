import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA

from pathlib import Path
import pandas as pd

ROOT = DATA / "Figure3_Figure4_TP_Definitions"
OUT = ROOT/'Figure3_Reconstructed'
SRC = ROOT/'Figure3_Updated/source_data'
F2 = ROOT/'results/pairwise_diagnostic_information_v1'
KEY = ['dataset','psm_id','isomer_pair_id']
STRATEGIES = ['Baseline','T','P','TP']


def main():
    states = pd.read_parquet(SRC/'paired_states.parquet')
    base = states.query('strategy == "Baseline"').set_index(KEY, verify_integrity=True)
    for historical, current in zip(['E','TE','PE','TPE'], STRATEGIES):
        variables = ['family','fold','baseline_state','state','strict_called','distinguishable','newly_matched_physical_peaks','new_sd_peak_assignments','new_side_cleavages']
        pd.testing.assert_frame_equal(states.loc[states.strategy.eq(historical)].set_index(KEY)[variables].sort_index(),
            states.loc[states.strategy.eq(current)].set_index(KEY)[variables].sort_index())
    pairs = pd.read_parquet(F2/'figure2_def/D3_directional_pairs.parquet').set_index(KEY, verify_integrity=True)
    cohort = pd.read_parquet(SRC/'cohort_audit.parquet').set_index('psm_id',verify_integrity=True)
    cohort_pairs = pairs.loc[pairs.index.get_level_values('psm_id').isin(cohort.index)]
    pairs = pairs.astype({"truth":int,"alternative":int})
    cohort_pairs = cohort_pairs.astype({"truth":int,"alternative":int})
    assert cohort_pairs.index.difference(base.index).empty and base.index.difference(cohort_pairs.index).empty
    for psm in ['peptide_sequence','candidate_sites','spectrum_id']:
        assert cohort[psm].equals(cohort[psm+'_legacy'].rename(psm))
    details = base[['family','fold','state']].join(cohort_pairs[['truth','alternative']]).reset_index()
    assert details.groupby('family').fold.nunique().max() == 1
    completeness = {}
    for pid, g in details.groupby('psm_id', sort=False):
        row = cohort.loc[pid]
        sites = set(map(int,row.candidate_sites.split(';')))
        assert row.phosphate_count == 1 and set(g.truth) == {int(row.true_position)}
        assert set(g.alternative) <= sites - {int(row.true_position)}
        completeness[pid] = (len(sites), set(g.alternative) == sites - {int(row.true_position)})
    errors = pd.read_parquet(SRC/'figure2_errors_with_actual_candidate.parquet')
    assert not errors.duplicated(KEY+['Method']).any()
    errors = errors.merge(pairs[['truth','alternative']].reset_index(),on=KEY,validate='m:1',how='left')
    assert errors.truth.notna().all()
    assert errors.Ground_truth.astype(int).eq(errors.truth).all()
    assert errors.actual_wrong_candidate.astype(int).eq(errors.alternative).all()
    mapping = errors.merge(details[KEY+['family','fold','state']],on=KEY,validate='m:1',how='outer',indicator=True)
    mapping['in_figure3'] = mapping._merge.ne('left_only')
    mapping['is_figure2_method_error'] = mapping._merge.ne('right_only')
    mapping.drop(columns='_merge').to_parquet(OUT/'figure2_figure3_cohort_mapping.parquet',index=False)
    rows = []
    for dataset,g in details.groupby('dataset'):
        e = errors.query('dataset == @dataset')
        m = mapping.query('dataset == @dataset and in_figure3 and is_figure2_method_error')
        rows.append(dict(dataset=dataset,figure3_pairs=len(g),figure3_unique_psms=g.psm_id.nunique(),
            figure3_complete_truth_alternative_psms=sum(completeness[p][1] for p in g.psm_id.unique()),
            figure3_complete_all_vs_all_psms=sum(completeness[p] == (2, True) for p in g.psm_id.unique()),
            full_figure2_truth_alternative_pairs=len(pairs.loc[dataset]),figure2_method_errors=len(e),
            mapped_method_errors=len(m),unmapped_method_errors=len(e)-len(m),distinct_mapped_pairs=m[KEY].drop_duplicates().shape[0],
            figure2_true_supported=e.category.eq('True-supported').sum(),figure3_baseline_true_supported=g.state.eq(2).sum()))
    pd.DataFrame(rows).to_csv(OUT/'baseline_cohort_audit.tsv',sep='\t',index=False)

if __name__ == '__main__':
    main()
