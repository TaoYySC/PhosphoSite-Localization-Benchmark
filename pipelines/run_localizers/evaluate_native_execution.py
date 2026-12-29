#!/usr/bin/env python3
"""Save a measured cell's PSM results and metrics immediately after execution."""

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

import argparse,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from pipelines.run_localizers.verification_common import read_tsv,save,js
from pipelines.run_localizers.evaluate_campaign import calculate,sites,top_sets,truth_credit

p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True)
p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
p.add_argument('--supported-charges',type=int,nargs='+',default=[2,3])
a=p.parse_args()
inputs=read_tsv(a.input_root/'benchmark_psm.tsv')
truth={r['psm_id']:r for r in read_tsv(a.input_root/'verified_truth.tsv')}
summary={r['spectrum_id']:r for r in read_tsv(a.output_root/'localization_summary.tsv')}
candidates=defaultdict(list)
cp=a.output_root/'candidate_scores.tsv'
if cp.exists():
    for r in read_tsv(cp):candidates[r['spectrum_id']].append(r)
rows=[]
for psm in inputs:
    s=summary.get(psm['spectrum_id']);cc=candidates.get(psm['spectrum_id'],[])
    top=top_sets(s.get('top_isoform_sets',''),1) if s else []
    if s and not top and cc:
        key='score' if a.method in {'PhosSight','DeepRescore2'} else 'probability' if a.method=='PTMProphet' else 'raw_score'
        values=[float(r[key]) for r in cc];best=max(values)
        top=sorted({sites(r.get('candidate_sites',r.get('position'))) for r,v in zip(cc,values) if np.isclose(v,best,atol=1e-12)})
    expected={(int(v),) for v in psm['candidate_sites'].split(';')}
    actual=[sites(r.get('candidate_sites',r.get('position'))) for r in cc]
    complete=set(actual)==expected and len(actual)==len(expected)
    tie_complete=str(s.get('tie_set_complete','True')).lower()=='true' if s else False
    confidence=None
    for key in ('probability_margin','deltaScore','score_margin','delta_score','raw_score','top_score','best_score'):
        try:
            v=float(s.get(key,'')) if s else float('nan')
            if math.isfinite(v):confidence=v;break
        except (TypeError,ValueError):pass
    if len(top)>1 and confidence is None:confidence=0.
    zero_theoretical_ions=(a.method=='AScorePro' and bool(cc) and
        all('ions_total' in r for r in cc) and all(int(r['ions_total'])==0 for r in cc))
    valid=bool(top) and set(top)<=expected and (complete or a.method=='LuciPHOr2') and tie_complete and confidence is not None and not zero_theoretical_ions
    pred=min(top) if top else ()
    t=sites(truth[psm['psm_id']]['true_phospho_sites'])
    supported=not (a.method=='DeepMS2-phospho' and int(psm['charge']) not in set(a.supported_charges))
    valid=valid and supported
    rows.append(dict(dataset=a.dataset,method=a.method,psm_id=psm['psm_id'],spectrum_id=psm['spectrum_id'],
        peptide_sequence=psm['peptide_sequence'],charge=int(psm['charge']),n_phospho=1,
        predicted_sites=';'.join(map(str,pred)),truth_sites=';'.join(map(str,t)),truth_verified=True,
        top_isoform_sets='|'.join(';'.join(map(str,x)) for x in top),tie_count=len(top),
        prediction_valid=valid,method_evaluable=valid,method_supported=supported,
        prediction_state='unsupported' if not supported else 'valid_tied' if valid and len(top)>1 else 'valid_unique' if valid else 'invalid_or_unresolved',
        is_correct=pred==t if valid else None,expected_correct_credit=truth_credit(top,t) if valid else None,
        truth_in_top_set=t in top if valid else None,confidence=confidence,common_evaluable=False,
        candidate_count_observed=len(cc) if cp.exists() else None,candidate_count_expected=len(expected),
        candidate_set_verified=complete,tie_set_complete=tie_complete,exclusion_reason='' if valid else 'NO_THEORETICAL_IONS_CHECK_SPECTRUM_METADATA' if zero_theoretical_ions else 'UNSUPPORTED_OR_MISSING_OR_INCOMPLETE_NATIVE_OUTPUT'))
universe={(a.dataset,r['peptide_sequence'],s) for r in inputs for s in sites(truth[r['psm_id']]['true_phospho_sites'])}
metrics,site,flr=calculate(a.dataset,a.method,rows,universe,len(inputs),len(inputs))
save(a.output_root/'evaluation/psm_results.parquet',rows)
save(a.output_root/'evaluation/metrics.csv',[metrics]);save(a.output_root/'evaluation/site_metrics.csv',[site])
save(a.output_root/'evaluation/flr_retention.csv',flr)
js(a.output_root/'evaluation/completed.json',dict(input_psms=len(inputs),evaluated_psms=metrics['evaluable_psms'],
    correct_psms=metrics['correct_psms'],incorrect_psms=metrics['incorrect_psms'],
    common_cohort_status='computed across all nine cells in unified report, not imputed here',truth_used_only_for_evaluation=True))
print(a.dataset,a.method,metrics['evaluable_psms'],'PSMs evaluated',flush=True)
