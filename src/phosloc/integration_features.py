"""Construct source blocks from cached matches and unchanged query spectra."""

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

import sys
sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.integration_common import *
import pickle
import itertools

FAMILIES = ['ladder','charge','phosphate','a','water','ammonia']


def indexed(frame, cols):
    values = [frame[c].to_numpy() for c in cols]
    return {pid:tuple(v[ix] for v in values) for pid,ix in frame.groupby(K,sort=False).indices.items()}


def presence(x,mass,candidate,k,tol=.02):
    left = x.searchsorted(mass-tol)
    right = x.searchsorted(mass+tol, 'right')
    sizes = right-left
    nodes = np.repeat(np.arange(len(mass)),sizes)
    peaks = np.repeat(left,sizes)+np.arange(len(nodes))-np.repeat(sizes.cumsum()-sizes,sizes)
    out = np.zeros((len(x),k), bool)
    out[peaks,candidate[nodes]] = True
    return out


def pair_depth(masks):
    integers = masks.astype(np.int32)
    count = integers.sum(0)
    return count[:,None]+count[None,:]-2*integers.T @ integers


def support_stats(mask, weight):
    specificity = 1 - mask.mean(1)
    return {'count':mask.sum(0), 'specific':(mask*(weight*specificity)[:,None]).sum(0),
            'exclusive':(mask & (mask.sum(1)==1)[:,None]).sum(0),
            'shared':(mask & (mask.sum(1)>1)[:,None]).sum(0)}


def main():
    import pyarrow
    import sklearn
    metadata = meta()
    by_id = metadata.set_index(K)
    design = json.loads((S/'design.json').read_text())
    protocol = json.loads((S/'protocol.json').read_text())
    payload = pickle.load((S/'payload.pkl').open('rb'))
    assert set(payload)==set(by_id.index)
    families = []
    for name,f in zip(FAMILIES, sorted(S.glob('B2*.parquet'))):
        table = read(f,columns=[K,'candidate_id','mz','change','fragment_id']).query("change == 'added'")
        families.append(indexed(table,['candidate_id','mz','fragment_id']))
    from phosloc.reconstruct_recovery import C as FIG3_PEAK_SOURCE, lookup as fig3_lookup
    peaks = fig3_lookup(FIG3_PEAK_SOURCE/'peaks',['peak_id','mz','intensity','depth'])
    i0 = read(S/'all_calls.parquet',filters=[('method','==','I0')]).set_index(K)
    assert i0.index.is_unique and set(i0.index) == set(by_id.index)
    descriptors = read(S/'descriptors.parquet')
    rstates = read(TARGET/'stage3_decision_aware_utilization/states.parquet')
    scores = read(S/'conditions.parquet', columns=KEYS+['fold','I0__native'])
    old_features = read(S/'features.parquet')
    physical = read(E/'physical.parquet')
    px = read(E/'prediction.parquet')
    coverage = read(E/'coverage.parquet')
    native = read(S/'native.parquet')
    quality = read(E/'quality.parquet').set_index(K)
    rows, psm_rows, audits = [], [], []
    for dataset, cohort in metadata.groupby('dataset'):
        pe = read(E/f'{dataset}_prediction_peaks.parquet')
        layer = pe[['raw','joint','support']].fillna(0).gt(0).any(axis=1)
        pe = pe[layer].drop_duplicates([K,'site','peak_id'])
        pred_peaks = indexed(pe,['site','peak_id'])
        del pe
        for r in cohort.itertuples(index=False):
            pid = r.psm_id
            record = payload[pid]
            sites = r.candidate_sites.split(';')
            idx = {site:j for j,site in enumerate(sites)}
            assert set(record['sites'])==set(sites) and record['spectrum_id']==r.spectrum_id and record['sequence']==r.peptide_sequence
            q = record['query']
            order = q[:,0].argsort(kind='stable')
            x,y = q[order].astype(float).T
            inverse = np.argsort(order)
            assert len(x) and y.max()>0
            left=x.searchsorted(x-35)
            right=x.searchsorted(x+35,'right')
            rank=np.array([1+(y[a:b]>value).sum() for a,b,value in zip(left,right,y)])
            depth=rank<=10
            if r.partition=='held_out':
                oldid,oldx,oldy,olddepth=peaks[pid]
                assert np.array_equal(oldid,np.arange(len(x))) and np.array_equal(oldx,x) and np.array_equal(oldy,y) and np.array_equal(olddepth,depth),pid
            weights=np.sqrt(y/y.max())
            standard = [(idx[site],float(node['Mz'])) for site in sites for node in record['sites'][site]
                        if node['Series'] in ('b','y') and node['Charge'] in (1,2) and not node['Loss']]
            assert standard
            ci,mass = map(np.array,zip(*standard))
            ci=ci.astype(int)
            b = presence(x,mass,ci,len(sites))
            physical_base=b & depth[:,None]
            standard_nodes=np.unique(mass.round(6))
            theoretical=presence(standard_nodes,mass,ci,len(sites),tol=.02)
            theoretical_depth=pair_depth(theoretical)
            raw_depth=pair_depth(physical_base)
            tri=np.triu_indices(len(sites),1)
            left_site = theoretical_depth[tri]
            right_site = raw_depth[tri]
            t=np.zeros_like(b)
            t_derived={}
            for name,lookup in zip(FAMILIES,families):
                ss,mm,_ = lookup.get(pid,([],[],[]))
                # Remove identical masses already represented for each candidate and deduplicate each family.
                seen = {(j, round(z,6)) for j,z in standard}
                additional = {(idx[str(site)],round(float(z),6)) for site,z in zip(ss,mm)} - seen
                add_ind=np.fromiter((j for j,_ in sorted(additional)),int)
                add_mass=np.fromiter((z for _,z in sorted(additional)),float)
                family=presence(x,add_mass,add_ind,len(sites))
                t |= family
                t_derived[f'T_{name}_available']=np.bincount(add_ind,minlength=len(sites))
                t_derived[f'T_{name}_weighted']=support_stats(family,weights)['specific']
            p=np.zeros_like(b)
            ps,pp=pred_peaks.get(pid,([],[]))
            p[inverse[np.asarray(pp,dtype=int)], np.fromiter((idx[str(c)] for c in ps),int)]=True
            e=b & ~depth[:,None]
            source_union=t | p | e
            broad_union=physical_base | source_union
            active=source_union.any(1)
            overlap=(t.any(1).astype(int)+p.any(1)+e.any(1))>1
            conflict=overlap & ((t.any(1)&np.any(t!=source_union,axis=1)) | (p.any(1)&np.any(p!=source_union,axis=1)) | (e.any(1)&np.any(e!=source_union,axis=1)))
            psm_rows.append({K:pid,'theory_min':left_site.min(),'theory_unresolved':(left_site==0).sum(),
                'theory_mean':left_site.mean(),'original_experimental_min':right_site.min(),
                'original_experimental_mean':right_site.mean(),'original_experimental_unresolved':(right_site==0).sum(),
                'weak_pair_fraction':(right_site==1).mean(), 'original_experimental_coverage':np.count_nonzero(right_site)/max(1,np.count_nonzero(left_site)),
                'original_diagnostic_peaks':(physical_base.any(1)&~physical_base.all(1)).sum(),
                'unobserved_theory_pairs':((left_site>0)&(right_site==0)).sum(),
                'original_common_peaks':physical_base.all(1).sum(), 'n_candidates':len(sites),
                'local_density':float(np.mean(right-left)), 'retained_fraction':depth.mean(),
                'fig4_i0_gap':i0.loc[pid,'gap'], 'conflict_fraction':conflict.sum()/max(1,active.sum()),
                'overlap_peaks':overlap.sum(),'specificity_loss_peaks':((broad_union.sum(1)>physical_base.sum(1))&physical_base.any(1)).sum(),
                'background':quality.loc[pid,'background'], 'source_disagreement':len({int(np.argmax(z.sum(0))) for z in [t,p,e] if z.any() and (z.sum(0)==z.sum(0).max()).sum()==1})>1})
            representation = dict(t_derived)
            for tag,mask in [('MT',t),('MP',p),('ME',e),('MU',broad_union)]:
                representation.update({f'{tag}_{key}':arr for key,arr in support_stats(mask,weights).items()})
            representation['E_original_support_lost_clean'] = (physical_base & ~presence(x,mass,ci,len(sites),tol=.01)).sum(0)
            representation['E_standard_tolerance_gain'] = (presence(x,mass,ci,len(sites),tol=.03)&~b).sum(0)
            for j,site in enumerate(sites):
                rows.append({K:pid,'site':site,**{key:val[j] for key,val in representation.items()}})
            audits.append({K:pid,'dataset':dataset,'partition':r.partition,'n_peaks':len(x),'candidate_set_verified':True,
                           'fig3_sorted_peak_id_mz_intensity_verified':r.partition=='held_out'})
        print(dataset,'source matches cached',flush=True)
    features=pd.DataFrame(rows)
    states=pd.DataFrame(psm_rows).merge(metadata,on=K,validate='one_to_one')
    states['agreement_votes']=(states[K].map(descriptors.agreement)*9).round().astype(int)
    states['i0_ambiguous']=states.fig4_i0_gap.le(.05)
    assert states.query("partition=='held_out'").groupby('dataset').i0_ambiguous.sum().tolist()==[473,1340]
    assert not states.duplicated(K).any() and len(states)==21791
    coverage["missing_channels"] = coverage.missing_channels.fillna("").map(lambda value: sum(bool(x) for x in str(value).split(",")))
    availability=coverage.set_index(KEYS+['source'])[['record','missing_channels','valid']].unstack('source')
    availability.columns=[f'P_{src}_{k}' for k,src in availability.columns]
    px=px.merge(availability.reset_index(),on=KEYS,validate='one_to_one')
    x=scores
    for block in [old_features,native,pd.DataFrame(rows),physical,px]:
        x=x.merge(block,on=KEYS,validate='one_to_one')
    assert len(x)==len(features)==104719 and not x.duplicated(KEYS).any()
    x=x.merge(states,on=K,validate='many_to_one')
    x['native']=x.I0__native
    gates=rstates.set_index(K)
    for slot,gate in enumerate(['gate_margin','gate_agreement','gate_quality']):
        for term in ['native','DeepMS2','DeepFLR','original_w']:
            x[f'inter{slot}_{term}']=x[term]*x[K].map(gates[gate])
    # Standard-only X descriptors. X_nearest combines expanded families, X_narrow uses expanded/corrected distance.
    e_columns=['X_depth','X_threshold','X_isotope','X_adaptive','X_offset','X_wider','X_retained','X_clean',
               'E_original_support_lost_clean','E_standard_tolerance_gain']
    p_intensity=[c for c in x if c.startswith('B_') and c.endswith(('_cos','_shared','_agree'))]
    p_mass=[c for c in x if c.startswith('B_') and c.endswith('_diag')]
    p_mass += [c for c in px if c.startswith('P_') or c.endswith(('_eligible','_zero','_represented','_activation'))]
    blocks={'T':[c for c in features if c.startswith('T_')], 'P_mass':p_mass, 'P_intensity':p_intensity,
            'E':e_columns, **{tag:[c for c in features if c.startswith(tag+'_')] for tag in ['MT','MP','ME','MU']}}
    for col in p_mass+p_intensity:
        x[col]=x[col].fillna(0).astype(float)
    used=sorted(set(sum(blocks.values(),[]) + design['PXD000138']['O3'] + design['PXD031171']['O4']))
    assert np.isfinite(x[used].to_numpy(float)).all()
    x[KEYS+['fold','dataset','group',CLUSTER,'true_position','partition']+used].to_parquet(ROOT/'source_feature_definitions/candidate_features.parquet',index=False)
    states.to_parquet(ROOT/'source_feature_definitions/observable_conditions.parquet',index=False)
    save(audits,'input_manifest/psm_audit.csv')
    feature_rows=[]
    for name,terms in blocks.items():
        for term in terms:
            feature_rows.append(dict(block=name,feature=term,origin='Targeted prediction archive' if name.startswith('P_') else 'Targeted standard-only archive' if term.startswith('X_') else 'Frozen query and cached matching/mass archives',prospective=True))
    save(feature_rows,'source_feature_definitions/source_blocks.csv')
    (ROOT/'source_feature_definitions/blocks.json').write_text(json.dumps(blocks,indent=2))
    lineage=[]
    for d,(o,h) in MATCHED.items():
        for model in ['I0','I4','Control','II4',o,h,'E2','E3','E4','E5','Support','Intensity']:
            terms=design[d].get(model,protocol['features'].get(model,[]))
            for term in terms:
                if term in design[d][o] or term in protocol['features']['Control']:
                    group='original'
                elif term == 'X_nearest' or term == 'X_narrow' or term.startswith(('A_','W')) or term in ['joint','reliable','exclusive','partial','additional_family','predicted_new']:
                    group='mixed or source-dependent'
                elif term.startswith('B_') or term in ['agreement','support','shared','extended']:
                    group='P'
                elif 'theory' in term:
                    group='T (archived observed descriptor)'
                elif term.startswith('X_') or term in ['adaptive','corrected','recovered','recovered_w']:
                    group='E (archived descriptor)'
                else:
                    group='gated additional descriptor'
                lineage.append(dict(dataset=d,model=model,feature=term,block=group))
        lineage.append(dict(dataset=d,model='DeepMS2',feature='native caller ranking/confidence',block='external reference'))
    save(lineage,'source_feature_definitions/archived_model_provenance.csv')
    inputs = [S/'partitions.csv', S/'design.json',S/'protocol.json',S/'payload.pkl',S/'conditions.parquet', S/'features.parquet',S/'native.parquet',
              S/'all_calls.parquet',S/'descriptors.parquet', E/'physical.parquet',E/'prediction.parquet', E/'coverage.parquet', E/'availability.parquet', E/'quality.parquet',
              V/'rankings.parquet',V/'scores.parquet',V/'weights.csv', TARGET/'stage3_decision_aware_utilization/states.parquet',
              TARGET/'stage4_confidence_estimation/features.parquet',TARGET/'stage4_confidence_estimation/confidence.parquet',
              *sorted(S.glob('B2*.parquet')),*sorted(E.glob('*_prediction_peaks.parquet')),*sorted((FIG3_PEAK_SOURCE/'peaks').glob('*.parquet')),
              FIG3/'psm_state.parquet',FIG3/'e_pairs.parquet',FIG3/'d_peak_trace.parquet', FIG3/'input_manifest.csv',
              PRELIM/'PRELIMINARY_REPORT.md',TARGET/'TARGETED_UTILIZATION_REPORT.md',MECH/'MECHANISTIC_REPORT.md']
    save([dict(path=str(f.relative_to(MAIN)),sha256=digest(f),bytes=f.stat().st_size) for f in inputs],'input_manifest/sources.csv')
    (ROOT/'input_manifest/versions.json').write_text(json.dumps(dict(numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__,sklearn=sklearn.__version__),indent=2))


if __name__=='__main__':
    main()
