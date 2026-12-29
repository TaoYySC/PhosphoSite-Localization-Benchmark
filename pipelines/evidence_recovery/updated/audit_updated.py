"""Write the cohort and provenance audit and verify figure formats."""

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
import hashlib
import subprocess
import pandas as pd
from pipelines.evidence_recovery.updated.summarize_updated import estimate
from PIL import Image

OUT=DATA / "Figure3_Figure4_TP_Definitions/Figure3_Updated"
R=OUT.parent/'results/pairwise_diagnostic_information_v1'
S=OUT/'source_data'
T=OUT/'tables'
keys=['dataset','psm_id','isomer_pair_id']

def main():
    detail=pd.read_csv(R/'figure2_error_pairs.tsv.gz',sep='\t',usecols=['Dataset','PSM_ID','Candidate_pair_ID','Method','Ground_truth','Original_localization']).rename(columns={'Dataset':'dataset','PSM_ID':'psm_id','Candidate_pair_ID':'isomer_pair_id','Original_localization':'actual_wrong_candidate'})
    classified=pd.read_parquet(S/'figure2_method_errors.parquet')
    traces=classified.merge(detail,on=keys+['Method'],how='left',validate='1:1')
    assert traces.actual_wrong_candidate.notna().all()
    pair=pd.read_parquet(S/'paired_states.parquet')
    evaluated=pair[pair.strategy.eq('Baseline')]
    relevant=traces.merge(evaluated[keys],on=keys,validate='m:1')
    traces.to_parquet(S/'figure2_errors_with_actual_candidate.parquet',index=False)
    relevant.to_parquet(S/'evaluated_errors_with_actual_candidate.parquet',index=False)
    truth_pairs=pd.read_parquet(R/'figure2_def/D3_directional_pairs.parquet',columns=keys)
    old=pd.read_parquet(OUT.parent/'results/manuscript_figures/main/Figure3_Unified_Scientific_Analysis/evidence_data/cohort.parquet',columns=['dataset','psm_id'])
    counts=[]
    for dataset,data in evaluated.groupby('dataset'):
        rows=lambda table:table[table.dataset.eq(dataset)]
        counts.append((dataset,len(rows(old)),rows(truth_pairs).psm_id.nunique(),len(rows(truth_pairs)),data.psm_id.nunique(),len(data),len(rows(traces)),len(rows(relevant)),rows(relevant)[keys].drop_duplicates().shape[0]))
    pd.DataFrame(counts,columns=['dataset','legacy_psms','figure2_psms','figure2_truth_alt_pairs','evaluated_psms','evaluated_pairs','figure2_method_errors','evaluated_method_errors','distinct_evaluated_error_pairs']).to_csv(T/'cohort_scope.tsv',sep='\t',index=False)
    all_rivals = pair.groupby(['dataset','strategy','psm_id','family'],as_index=False).agg(
        baseline=('baseline_distinguishable','all'), expanded=('distinguishable','all'))
    psm_rows = []
    for (dataset,strategy), group in all_rivals.groupby(['dataset','strategy']):
        recovery = estimate(group, ~group.baseline & group.expanded, ~group.baseline)
        psm_rows.append((dataset,strategy,len(group),*recovery,int((group.baseline & ~group.expanded).sum())))
    pd.DataFrame(psm_rows,columns=['dataset','strategy','total_psms','recovered','eligible_psms',
        'rate','low','high','lost']).to_csv(T/'legacy_all_rivals_psm_recovery.tsv',sep='\t',index=False)
    example=pair[pair.psm_id.str.contains('25.raw:scan=4821|15.raw:scan=3168',regex=True)]
    example.to_csv(T/'legacy_examples_on_revised_baseline.tsv',sep='\t',index=False)
    shifts=pd.read_parquet(S/'shift_controls.parquet').merge(evaluated[keys+['baseline_state']],on=keys,validate='m:1')
    shifts['matched']=shifts.new_sd_peak_assignments.gt(0)
    shifts['eligible']=shifts.baseline_state.ne(2)
    shifts['gained']=shifts.eligible & shifts.state.eq(2)
    shifts['lost']=~shifts.eligible & shifts.state.ne(2)
    bg=shifts.groupby(['dataset','strategy','shift_da']).agg(pairs=('state','size'),matched=('matched','sum'),eligible=('eligible','sum'),gained=('gained','sum'),lost=('lost','sum')).reset_index()
    bg['match_rate']=bg.matched/bg.pairs
    bg['recovery_rate']=bg.gained/bg.eligible
    bg.to_csv(T/'matching_controls_by_shift.tsv',sep='\t',index=False)
    inventory=[]
    for folder,kind,source in [('updated','Updated','paired_states.parquet'),('new','Newly generated','paired_states.parquet'),('unchanged','Unchanged','Figure_3.pdf'),('supplementary','Unchanged supplementary','Figure_3.pdf')]:
        for path in sorted((OUT/folder).iterdir()):
            if path.suffix not in ('.pdf','.png'):continue
            if folder in ('updated','new'):
                if path.suffix=='.png':
                    with Image.open(path) as image:
                        assert all(abs(dpi-600)<.1 for dpi in image.info['dpi']),path
                else:
                    assert len(subprocess.check_output(['pdfimages','-list',path],text=True).splitlines())==2,path
                    assert 'Bold' not in subprocess.check_output(['pdffonts',path],text=True),path
                    assert path.with_suffix('.png').exists(),path
            if path.stem.startswith('spectrum_specificity_loss'): data='integration_loss_case.tsv'
            elif path.stem.startswith('spectrum') and folder=='updated': data='candidate_spectra.json'
            elif path.stem.startswith('peak_quality'): data='peak_evidence.parquet'
            elif path.stem.startswith('target_vs_shifted'): data='matching_controls.tsv'
            else: data=source
            inventory.append((str(path.relative_to(OUT)),kind,data,hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(inventory,columns=['file','status','source','sha256']).to_csv(OUT/'figure_manifest.tsv',sep='\t',index=False)

if __name__=='__main__':main()
