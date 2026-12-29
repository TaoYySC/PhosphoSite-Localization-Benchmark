"""Recover native deltaScore with explicit handling of a missing PSMscore header.

Source contract: tools/luciphor2/luciphor2_src.zip, src/lucxor/PSM.java
getResults() always writes PSMscore after numRPS. LucXor.java's header switch
does not cover every supported selection mode. Native files are never changed.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd


def read_native(path):
    with Path(path).open() as handle:
        reader=csv.reader(handle,delimiter='\t');header=next(reader)
        rows=list(reader)
    widths={len(row) for row in rows}
    if widths=={len(header)+1}:
        header.insert(header.index('numRPS')+1,'PSMscore')
        repaired=True
    elif widths=={len(header)}:
        repaired=False
    else:
        raise ValueError(f'Unexpected native row widths: {path}: {widths}')
    frame=pd.DataFrame(rows,columns=header)
    if frame.specId.duplicated().any():raise ValueError(f'Duplicate native specId: {path}')
    for key in ['deltaScore','pep1score','pep2score']:
        frame[key]=pd.to_numeric(frame[key],errors='raise')
    # Native scores are rounded at export, so permit only the rounding residual.
    if not np.allclose(frame.deltaScore,frame.pep1score-frame.pep2score,atol=3e-6,rtol=1e-6):
        raise ValueError(f'Native deltaScore identity failed: {path}')
    return frame.set_index('specId'),repaired


def apply(long,out,digest):
    audit=[];sources={};cache={}
    for source,group in long[long.method.eq('LuciPHOr2')].groupby('native_prediction_source'):
        summary=pd.read_csv(Path(source)/'localization_summary.tsv',sep='\t',dtype=str,keep_default_na=False).set_index('psm_id')
        for index,row in group.iterrows():
            if row.psm_id not in summary.index:
                if row.method_evaluable:raise ValueError(f'Missing evaluable native PSM: {row.psm_id}')
                continue
            entry=summary.loc[row.psm_id]
            origin=entry.get('native_prediction_source') or source
            path=Path(origin)/'native_results.tsv'
            if path not in cache:
                cache[path]=read_native(path)
                sources[str(path)]=dict(input_path=str(path),sha256=digest(path))
            native,repaired=cache[path];record=native.loc[entry.specId]
            if record.peptide!=row.peptide_sequence:
                raise ValueError(f'Native peptide mapping differs: {row.psm_id}')
            value=float(record.deltaScore)
            audit.append(dict(dataset=row.dataset,psm_id=row.psm_id,native_path=str(path),
                spec_id=entry.specId,header_repaired=repaired,old_confidence=row.confidence,
                native_delta_score=value,confidence_changed=not np.isclose(row.confidence,value,atol=1e-12),
                native_score_identity_error=abs(value-float(record.pep1score)+float(record.pep2score))))
            long.at[index,'confidence']=value
    pd.DataFrame(audit).to_csv(out/'audits/luciphor_confidence_readback.csv',index=False)
    return long,list(sources.values())
