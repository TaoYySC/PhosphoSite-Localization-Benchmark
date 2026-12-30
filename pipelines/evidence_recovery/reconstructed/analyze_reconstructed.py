import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA as DATA_ROOT

from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
from pipelines.evidence_recovery.reconstructed.audit_reconstructed import KEY, OUT, SRC, STRATEGIES

DATA = DATA_ROOT / 'Figure3_Figure4_TP_Definitions/Figure3_Reconstructed/scripts/data'
EXPANSIONS = STRATEGIES[1:]
ORIGINAL=(2.,0.,2)
STRICT=(3.,1.,2)
GRID=list(product([1.,1.25,1.5,2.,3.,4.,6.,10.],[0.,.25,.5,1.,2.],[1,2,3,4]))
TARGETS=[.995,.99,.98,.95]
LIMITATIONS=['Recovered True-supported','Theoretical','Experimental observation','Quality or cleavage','Ambiguous','Conflicting','Indeterminate']
PSM_STATES=['Correctly resolved','Incorrectly resolved','Partially resolved','Unresolved']


def write(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA/f'{name}.tsv',index=False,sep='\t',na_rep='NA')
    return frame


class ClusterBootstrap:
    def __init__(self,family):
        self.ids,unique = pd.factorize(family,sort=True)
        self.n=len(unique)
        rng=np.random.default_rng(71305)
        self.weights=rng.multinomial(self.n,np.full(self.n,1/self.n),size=1000).astype(float)

    def total(self,selector):
        return self.weights@np.bincount(self.ids,weights=selector,minlength=self.n)

    def ratio(self,numerator,denominator):
        numerator,denominator=np.asarray(numerator,float),np.asarray(denominator,float)
        n,d=np.sum(numerator),np.sum(denominator)
        dr=self.total(denominator)
        nr=self.total(numerator)
        samples=np.divide(nr,dr,out=np.full(len(dr),np.nan),where=dr!=0)
        return (n/d,*np.nanquantile(samples,[.025,.975])) if d else (np.nan,)*3

    def median(self,values):
        values=np.asarray(values,float)
        valid=np.isfinite(values)
        if not valid.any(): return (np.nan,)*3
        values,ids=values[valid],self.ids[valid]
        order=np.argsort(values)
        values,ids=values[order],ids[order]
        samples=[]
        for weights in self.weights:
            cumulative=np.cumsum(weights[ids]); total=cumulative[-1]
            if total:
                lo=np.searchsorted(cumulative,np.floor((total+1)/2),side='left')
                hi=np.searchsorted(cumulative,np.floor(total/2)+1,side='left')
                samples.append((values[lo]+values[hi])/2)
        return np.median(values),*np.quantile(samples,[.025,.975])


def call(g,threshold):
    ratio,margin,cleavages=threshold
    a,b=g.true_intensity.to_numpy(),g.alt_intensity.to_numpy()
    winner_is_1=b>a
    win,lose=np.maximum(a,b),np.minimum(a,b)
    cuts=np.where(winner_is_1,g.alt_cuts,g.true_cuts)
    reliable=(win>lose)&(win>=ratio*lose)&(win-lose>=margin)&(cuts>=cleavages)
    return np.where(reliable,np.where(winner_is_1,-1,1),0)


def measures(calls, mask, boot):
    if mask is None: mask=np.ones(len(calls),bool)
    correct=(calls==1)&mask
    incorrect=(calls==-1)&mask
    called=correct|incorrect
    acc,acc_lo,acc_hi=boot.ratio(correct,called)
    cov,cov_lo,cov_hi=boot.ratio(called,mask)
    return dict(n=int(mask.sum()),correct=int(correct.sum()),incorrect=int(incorrect.sum()),uncalled=int(mask.sum()-called.sum()),
        accuracy=acc,accuracy_low=acc_lo,accuracy_high=acc_hi,coverage=cov,coverage_low=cov_lo,coverage_high=cov_hi)


def graph_state(edges, truth):
    nodes=set(edges.candidate_0)|set(edges.candidate_1)
    assert len(edges)==len(nodes)*(len(nodes)-1)//2
    wins={node:set() for node in nodes}
    for a,b,state in edges[['candidate_0','candidate_1','state']].itertuples(index=False,name=None):
        if state==2: wins[a].add(b)
        elif state==3: wins[b].add(a)
    reach={node:set(wins[node]) for node in nodes}
    for k in nodes:
        for i in nodes:
            if k in reach[i]: reach[i].update(reach[k])
    cyclic=any(node in reach[node] for node in nodes)
    winners=[node for node in nodes if len(wins[node])==len(nodes)-1]
    assert len(winners)<=1
    if cyclic: state='Unresolved'
    elif winners: state=PSM_STATES[int(winners[0]!=truth)]
    elif any(wins.values()): state='Partially resolved'
    else: state='Unresolved'
    return dict(state=state,cycle=cyclic,legal_candidates=len(nodes),pair_edges=len(edges),
        winner=winners[0] if winners and not cyclic else None,truth_beats=len(wins[truth]),
        truth_distinguished=len(wins[truth])+sum(truth in wins[n] for n in nodes),
        unresolved_competitors=len(nodes)-1-len(wins[truth])-sum(truth in wins[n] for n in nodes))


def main():
    pairs=pd.read_parquet(DATA/'pair_metrics.parquet')
    pairs['coverage']=pairs.matched_theoretical/pairs.theoretical.replace(0,np.nan)
    pairs['cleavage_coverage']=pairs.matched_cleavages/pairs.theoretical_side_cleavages.replace(0,np.nan)
    graph=pd.read_parquet(DATA/'full_candidate_graph.parquet')
    assignments=pd.read_parquet(DATA/'assignment_trace.parquet')
    competing=pd.read_parquet(DATA/'integration_peak_competition.parquet')
    bootstrap=[]; summary=[]; direction=[]; curves=[]; targets=[]; calibration=[]; remaining=[]; mechs=[]; psm_rows=[]; distinguishability=[]; fold_points=[]
    for dataset,cohort in pairs.groupby('dataset',sort=True):
        groups={s:cohort[cohort.strategy.eq(s)].sort_values(KEY).reset_index(drop=True) for s in STRATEGIES}
        base=groups['Baseline']
        boot=ClusterBootstrap(base.family)
        basetrue=base.state.eq(2).to_numpy()
        for strategy,g in groups.items():
            assert g[KEY+['family','fold']].equals(base[KEY+['family','fold']])
            g['fixed_coverage']=g.matched_fixed/base.theoretical.replace(0,np.nan)
            g['fixed_cleavage_coverage']=g.matched_fixed_cleavages/base.theoretical_side_cleavages.replace(0,np.nan)
            if strategy=='Baseline':
                base['fixed_coverage']=g.fixed_coverage
                base['fixed_cleavage_coverage']=g.fixed_cleavage_coverage
            for col in ['theoretical','observed','observed_side_cleavages','coverage','fixed_coverage','cleavage_coverage','fixed_cleavage_coverage','peak_gained','peak_lost','newly_supported_side_cleavages']:
                delta=(g[col]-base[col]).to_numpy()
                med,lo,hi=boot.median(delta)
                finite=np.isfinite(delta)
                q1,q3=np.quantile(delta[finite],[.25,.75]) if finite.any() else (np.nan,np.nan)
                bootstrap.append(dict(dataset=dataset,strategy=strategy,metric=f'paired_change_{col}',denominator=int(finite.sum()),estimate=med,low=lo,high=hi,q1=q1,q3=q3))
            gains=(~basetrue)&g.state.eq(2).to_numpy()
            losses=basetrue&g.state.ne(2).to_numpy()
            net=gains.astype(int)-losses.astype(int)
            summary.append(dict(dataset=dataset,strategy=strategy,analytical_unit='pair',n=len(g),
                true_supported=g.state.eq(2).sum(),alternative_supported=g.state.eq(3).sum(),gained=gains.sum(),lost=losses.sum(),net=net.sum(),
                **{col:int(g[col].sum()) for col in ['theoretical','theoretical_gained','theoretical_lost','observed','peak_gained','peak_lost','peak_reassigned','gained_unmatched','gained_previously_matched','newly_supported_side_cleavages']}))
            est,lo,hi=boot.ratio(net,np.ones(len(g)))
            bootstrap.append(dict(dataset=dataset,strategy=strategy,metric='net_true_supported_fraction',denominator=len(g),estimate=est,low=lo,high=hi))
            original_indistinguishable=~base.distinguishable.to_numpy()
            recovered_distinguishable=original_indistinguishable & g.distinguishable.to_numpy()
            distinguishability.append(dict(dataset=dataset,strategy=strategy,complete_pair_denominator=len(g),baseline_indistinguishable=int(original_indistinguishable.sum()),recovered=int(recovered_distinguishable.sum()),lost=int((~original_indistinguishable & ~g.distinguishable.to_numpy()).sum())))
            call_matrix=np.stack([call(g,t) for t in GRID])
            original=call_matrix[GRID.index(ORIGINAL)]
            strict=call_matrix[GRID.index(STRICT)]
            assert np.array_equal(original,np.where(g.state==2,1,np.where(g.state==3,-1,0)))
            assert np.array_equal(strict!=0,g.strict)
            folds=g.fold.to_numpy()
            for threshold,calls in zip(GRID,call_matrix):
                curves.append(dict(dataset=dataset,strategy=strategy,ratio=threshold[0],margin=threshold[1],min_cleavages=threshold[2],
                    operating_point='Original' if threshold==ORIGINAL else 'Stricter' if threshold==STRICT else '',**measures(calls,None,boot)))
                for fold in sorted(set(folds)):
                    heldout=calls[folds==fold]
                    fold_points.append((dataset,strategy,*threshold,int(fold),len(heldout),int((heldout==1).sum()),int((heldout==-1).sum()),int((heldout==0).sum())))
            for target in TARGETS:
                frozen=np.zeros(len(g),int)
                failures=[]
                for fold in sorted(set(folds)):
                    train=folds!=fold
                    positive=(call_matrix[:,train]==1).sum(axis=1)
                    called=(call_matrix[:,train]!=0).sum(axis=1)
                    candidates=np.flatnonzero((called>0)&(positive>=target*called))
                    if not len(candidates):
                        failures.append(int(fold))
                        calibration.append(dict(dataset=dataset,strategy=strategy,target=target,fold=fold,status='No training threshold meets target'))
                        continue
                    idx=max(candidates,key=lambda i:(called[i],positive[i],-i))
                    test=~train
                    frozen[test]=call_matrix[idx,test]
                    calibration.append(dict(dataset=dataset,strategy=strategy,target=target,fold=fold,status='Selected',ratio=GRID[idx][0],margin=GRID[idx][1],min_cleavages=GRID[idx][2],training_calls=called[idx],training_correct=positive[idx],heldout_calls=(frozen[test]!=0).sum(),heldout_correct=(frozen[test]==1).sum()))
                if failures:
                    targets.append(dict(dataset=dataset,strategy=strategy,target=target,n=len(g),status=f'No qualifying training threshold in folds {failures}'))
                else:
                    stats=measures(frozen,None,boot)
                    status='Achieved' if stats['accuracy']>=target else 'Held-out accuracy below target' if stats['correct']+stats['incorrect'] else 'No held-out calls'
                    targets.append(dict(dataset=dataset,strategy=strategy,target=target,status=status,achievable_coverage=stats['coverage'] if status=='Achieved' else np.nan,**stats))
            if strategy=='Baseline': continue
            newcalls=np.where(g.new_state==2,1,np.where(g.new_state==3,-1,0))
            direction.append(dict(dataset=dataset,strategy=strategy,cohort='New evidence alone',
                true_favoring=(g.new_true_intensity>g.new_alt_intensity).sum(),alternative_favoring=(g.new_true_intensity<g.new_alt_intensity).sum(),equal=(g.new_true_intensity==g.new_alt_intensity).sum(),**measures(newcalls,None,boot)))
            for label,selection in [('Baseline uncalled',base.state.lt(2).to_numpy()),('Baseline correct, state changed',basetrue & (original!=1))]:
                direction.append(dict(dataset=dataset,strategy=strategy,cohort=label,**measures(original,selection,boot)))
            weakest=np.where(g.true_intensity>g.alt_intensity,g.true_cuts,np.where(g.alt_intensity>g.true_intensity,g.alt_cuts,np.maximum(g.true_cuts,g.alt_cuts)))
            g['limitation']=np.select([g.state.eq(2),g.state.eq(3),g.theoretical.eq(0)&g.observed.eq(0),
                g.observed.eq(0),weakest<2,g.state.eq(1)], [LIMITATIONS[j] for j in [0,5,1,2,3,4]],default=LIMITATIONS[6])
            g.loc[g.theoretical.eq(0)&g.observed.gt(0)&g.state.lt(2),'limitation']=LIMITATIONS[6]
            g[KEY+['strategy','limitation','theoretical','observed']].assign(original_nontrue=~basetrue).to_parquet(DATA/f'limitations_{dataset}_{strategy}.parquet',index=False)
            for label in LIMITATIONS:
                n=((~basetrue)&g.limitation.eq(label)).sum()
                remain=(~basetrue)&g.limitation.eq(label)
                est,lo,hi=boot.ratio(remain,~basetrue)
                remaining.append(dict(dataset=dataset,strategy=strategy,limitation=label,count=n,n=(~basetrue).sum(),fraction=est,low=lo,high=hi))
        for a,b in combinations(EXPANSIONS,2):
            delta=groups[a].state.eq(2).to_numpy(int)-groups[b].state.eq(2).to_numpy(int)
            est,lo,hi=boot.ratio(delta,np.ones(len(base)))
            bootstrap.append(dict(dataset=dataset,strategy=f'{a} minus {b}',metric='paired_true_supported_fraction',denominator=len(base),estimate=est,low=lo,high=hi))
        combined=pd.concat(groups.values(),ignore_index=True)
        combined.to_parquet(DATA/f'derived_pairs_{dataset}.parquet',index=False)
        for strategy,g in combined.groupby('strategy'):
            assert len(g)==len(base)
        # Retained overlap convention uses physical IDs once per PSM across all pair contexts.
        evidence=pd.read_parquet(SRC/'peak_evidence.parquet').query('dataset == @dataset and strategy in ["T","P","Baseline"]')
        archived=pd.read_csv(DATA_ROOT / 'Figure3_Figure4_TP_Definitions/Figure3_Updated/tables/jaccard.tsv',sep='\t').query('dataset == @dataset and source_a == "T" and source_b == "P"')
        # Legacy physical overlap includes rounded coordinate in its key. Test identifiers by direct reconstruction below.
        overlap=[]
        for identity,columns in [('physical_peak',['psm_id','peak_id']),('side_cleavage',[*KEY,'side','cleavage']),('true_supported_pair',KEY)]:
            if identity=='true_supported_pair':
                ss=[set(zip(*(groups[s].loc[(~basetrue)&groups[s].state.eq(2),c] for c in columns))) for s in ['T','P']]
            else:
                original_ids=set(evidence.loc[evidence.strategy.eq("Baseline"),columns].itertuples(index=False,name=None))
                ss=[set(evidence.loc[evidence.strategy.eq(s),columns].itertuples(index=False,name=None))-original_ids for s in ['T','P']]
            i,u=len(ss[0]&ss[1]),len(ss[0]|ss[1]); ref=archived.query('identity==@identity').iloc[0]
            overlap.append(dict(dataset=dataset,identity=identity,intersection=i,union=u,T_only=len(ss[0])-i,P_only=len(ss[1])-i,
                jaccard=i/u if u else np.nan,archived_intersection=ref.intersection,archived_union=ref.union,archive_agrees=(i,u)==(ref.intersection,ref.union)))
        write(f'overlap_{dataset}',overlap)
        recover={s:(~basetrue)&groups[s].state.eq(2).to_numpy() for s in EXPANSIONS}
        single=recover['T']|recover['P']; lost=single&~recover['TP']; joint=recover['TP']&~single
        counts=(single.sum(),lost.sum(),joint.sum(),recover['TP'].sum())
        assert counts[0]-counts[1]+counts[2]==counts[3]
        # One trace per successful single strategy per lost pair. Collapse frequencies by unique pair later.
        eid=assignments.query('dataset == @dataset').set_index([*KEY,'strategy']).sort_index()
        comp=competing.query('dataset == @dataset')
        shared={}
        for key, observations in comp.groupby([*KEY,'single_strategy','peak_id']):
            added_sides=set(observations.loc[observations.added_coordinate,'side'])
            if observations.side.nunique()==2 and added_sides:
                shared[key]=added_sides
        for i in np.flatnonzero(lost):
            row=base.iloc[i]; key=tuple(row[c] for c in KEY)
            single_names=[s for s in ['T','P'] if recover[s][i]]
            tp=groups['TP'].iloc[i]
            tp_assign=(eid.loc[(*key,'TP'),:].dropna(subset=['side']).set_index('peak_id')
                       if (*key,'TP') in eid.index else pd.DataFrame(columns=['side']))
            for s in single_names:
                local=groups[s].iloc[i]
                pre=eid.loc[(*key,s),:].dropna(subset=['side']).set_index('peak_id')
                missing=set(pre.index)-set(tp_assign.index)
                # Competing coordinate traces cover baseline removals. Newly gained single-source removals are traced separately.
                share=any(1-int(pre.loc[pk,'side']) in shared.get((*key,s,pk),set()) for pk in missing)
                reassigned=any(pre.loc[pk,'side']!=tp_assign.loc[pk,'side'] for pk in set(pre.index)&set(tp_assign.index))
                old_ratio=local.true_intensity/local.alt_intensity if local.alt_intensity else np.inf
                new_ratio=tp.true_intensity/tp.alt_intensity if tp.alt_intensity else (np.inf if tp.true_intensity else 0)
                rowm=dict(zip(KEY,key),single_strategy=s,shared_verified=share,diagnostic_peak_lost=bool(missing),
                    alternative_intensity_increased=tp.alt_intensity>local.alt_intensity+1e-12,ratio_reduced=new_ratio<old_ratio,
                    true_cleavages_reduced=tp.true_cuts<local.true_cuts,side_reassigned=reassigned,pre_true_tic=local.true_intensity,post_true_tic=tp.true_intensity,
                    pre_alt_tic=local.alt_intensity,post_alt_tic=tp.alt_intensity,pre_true_cuts=local.true_cuts,post_true_cuts=tp.true_cuts,pre_alt_cuts=local.alt_cuts,post_alt_cuts=tp.alt_cuts)
                mechs.append(rowm)
        truths=base.drop_duplicates('psm_id').set_index('psm_id')
        for (pid,s),edges in graph.query('dataset == @dataset').groupby(['psm_id','strategy']):
            truthrow=truths.loc[pid]
            result=graph_state(edges,int(truthrow.candidate_0))
            psm_rows.append(dict(dataset=dataset,psm_id=pid,strategy=s,family=truthrow.family,fold=truthrow.fold,**result))
    summary=write('pair_summary',summary)
    write('accuracy_coverage_grid',curves)
    write('distinguishability_denominators',distinguishability)
    write('accuracy_by_heldout_fold',pd.DataFrame(fold_points,columns=['dataset','strategy','ratio','margin','min_cleavages','fold','n','correct','incorrect','uncalled']))
    write('fixed_accuracy',targets)
    write('fold_calibration',calibration)
    write('new_evidence_evaluation',direction)
    write('remaining_limitations',remaining)
    mech=write('integration_loss_trace',mechs)
    counts=[]
    labels=['shared_verified','diagnostic_peak_lost','alternative_intensity_increased','ratio_reduced','true_cleavages_reduced','side_reassigned']
    for dataset,g in mech.groupby('dataset'):
        flags=g.groupby(KEY)[labels].any()
        flags['indeterminate']=~flags.any(axis=1)
        families=pairs.query('dataset==@dataset').drop_duplicates(KEY).set_index(KEY).loc[flags.index,'family']
        boot=ClusterBootstrap(families)
        for label in flags:
            est,lo,hi=boot.ratio(flags[label],np.ones(len(flags)))
            counts.append(dict(dataset=dataset,mechanism=label,n=len(flags),count=flags[label].sum(),fraction=est,low=lo,high=hi))
    write('integration_loss_frequencies',counts)
    psm=write('psm_resolution',psm_rows)
    psumm=[]; flows=[]
    for dataset,g in psm.groupby('dataset'):
        group={s:g[g.strategy.eq(s)].sort_values('psm_id').reset_index(drop=True) for s in STRATEGIES}
        base=group['Baseline']
        boot=ClusterBootstrap(base.family)
        for s,r in group.items():
            assert r[['psm_id','legal_candidates','pair_edges']].equals(base[['psm_id','legal_candidates','pair_edges']])
            tf=r.state.eq(PSM_STATES[0]); before=base.state.eq(PSM_STATES[0]); incorrect=r.state.eq(PSM_STATES[1]); resolved=tf|incorrect
            matrix=pd.crosstab(base.state,r.state).reindex(index=PSM_STATES,columns=PSM_STATES,fill_value=0)
            assert matrix.to_numpy().sum()==len(base)
            for origin in matrix.index:
                for dest in matrix.columns: flows.append(dict(dataset=dataset,strategy=s,baseline=origin,expanded=dest,count=int(matrix.loc[origin,dest])))
            psumm.append(dict(dataset=dataset,strategy=s,analytical_unit='PSM',n=len(r),correctly_resolved=tf.sum(),new_correct=(~before&tf).sum(),lost_correct=(before&~tf).sum(),
                incorrectly_resolved=incorrect.sum(),partially_resolved=r.state.eq(PSM_STATES[2]).sum(),unresolved=r.state.eq(PSM_STATES[3]).sum(),cycles=r.cycle.sum(),correctness_among_resolved=tf.sum()/resolved.sum(),all_edges=r.pair_edges.sum()))
            for label,num,den in [('correctly_resolved',tf,np.ones(len(r))),('correctness_among_resolved',tf,resolved),('paired_change_correctly_resolved',tf.to_numpy(int)-before.to_numpy(int),np.ones(len(r)))]:
                est,lo,hi=boot.ratio(num,den)
                bootstrap.append(dict(dataset=dataset,strategy=s,metric=label,denominator=int(np.sum(den)),estimate=est,low=lo,high=hi))
    write('psm_transition_counts',flows)
    pd.concat([summary,pd.DataFrame(psumm)],ignore_index=True).to_csv(OUT/'analysis_summary.tsv',sep='\t',index=False,na_rep='NA')
    pd.DataFrame(bootstrap).to_csv(OUT/'statistical_results.tsv',sep='\t',index=False,na_rep='NA')

if __name__=='__main__': main()
