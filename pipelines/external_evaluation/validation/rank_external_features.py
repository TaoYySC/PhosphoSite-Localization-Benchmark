"""Fit only the missing matched configurations using the archived ranker protocol."""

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
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar

MODIFIERS = {
 'Theory limitation': ('theory_min','le'),
 'Experimental limitation': ('original_experimental_coverage','le'),
 'Mass-indistinguishable pair': ('original_experimental_unresolved','gt_fixed'),
 'Weak evidence': ('original_experimental_min','le'),
 'Original ambiguity': ('i0_ambiguous','gt_fixed'),
 'Low method agreement': ('agreement_votes','le_fixed'),
 'Source conflict': ('conflict_fraction','gt'),
}


def main():
    x=read(ROOT/'source_feature_definitions/candidate_features.parquet')
    states=read(ROOT/'source_feature_definitions/observable_conditions.parquet')
    old=read(V/'rankings.parquet',filters=[('method','in',sum((list(pair) for pair in MATCHED.values()),[]))])
    secondary=read(S/'all_calls.parquet',filters=[('method','in',['I0','I4','Control','II4','DeepMS2'])])
    designs=json.loads((S/'design.json').read_text())
    blocks=json.loads((ROOT/'source_feature_definitions/blocks.json').read_text())
    source={'T':blocks['T']+blocks['MT'],'P':blocks['P_mass']+blocks['P_intensity']+blocks['MP'],'E':blocks['E']+blocks['ME']}
    calls, coefficients, all_scores, selection, condition_rows, thresholds, screen = [],[],[],[],[],[],[]
    spec_export={}
    for dataset,g in x.groupby('dataset'):
        original,enhanced=MATCHED[dataset]
        g=g.sort_values(KEYS).reset_index(drop=True)
        start=np.flatnonzero(~g[K].duplicated())
        n=np.diff(np.r_[start,len(g)])
        row_psm=np.repeat(np.arange(len(start)),n)
        ids=g[K].values[start]
        folds=g.fold.to_numpy()
        psm_folds=folds[start]
        dev=psm_folds>0
        frozen=states.set_index(K).loc[ids].copy()
        assert frozen.assign(fold=psm_folds).groupby(CLUSTER).fold.nunique().max()==1
        assert np.array_equal(psm_folds<0, frozen.partition.eq('held_out'))
        truth=g.site.eq(g.true_position).to_numpy()
        true=np.flatnonzero(truth)
        assert np.array_equal(row_psm[true], np.arange(len(start)))
        out=g[KEYS+['dataset','fold']].copy()
        archive=read(V/'scores.parquet', columns=KEYS+[original,enhanced]).set_index(KEYS).loc[pd.MultiIndex.from_frame(g[KEYS])]
        orig=designs[dataset][original]
        spec={name:orig+sum((source[s] for s in chosen),[]) for name,chosen in CONFIGS.items()}
        spec['CTPE_union']=orig + blocks['MU']+blocks['T']+blocks['E']+blocks['P_mass']+blocks['P_intensity']
        spec['CP_mass']=orig+blocks['MP']+blocks['P_mass']
        spec['CTPE_mass']=spec['CTPE'][:]
        spec['CTPE_mass']=[c for c in spec['CTPE_mass'] if c not in blocks['P_intensity']]
        results={}
        for condition,(variable,operator) in MODIFIERS.items():
            a=frozen[variable].to_numpy(float)
            cutoff=4 if variable=='agreement_votes' else 0 if 'fixed' in operator else np.median(a[dev])
            if variable=='original_experimental_min':
                # Use the established one-peak boundary to allow positive-but-weak pairs in this stratum.
                cutoff=1
            membership=a<=cutoff if operator.startswith('le') else a>cutoff
            frozen[condition]=membership
            thresholds.append(dict(dataset=dataset,condition=condition,variable=variable,cutoff=cutoff,operator=operator,
                availability='after T/P/E extraction' if condition=='Source conflict' else 'original information',dev_n=int(dev.sum()),dev_high=int((dev&membership).sum())))
        condition_rows.append(frozen.reset_index())

        def score(name,terms):
            terms=list(dict.fromkeys(terms))
            v=g[terms].to_numpy(float)
            v-=np.add.reduceat(v,start,axis=0)[row_psm]/n[row_psm,None]
            z=np.empty(len(g))
            for fold in [-1,1,2,3,4]:
                tr=(folds>0)&(folds!=fold)
                te=folds<=0 if fold==-1 else folds==fold
                sd=v[tr].std(0)
                sd[sd<1e-10]=1
                fit=LogisticRegression(C=1,max_iter=1000).fit(v[tr]/sd,truth[tr])
                assert fit.n_iter_.max()<1000
                beta=fit.coef_[0]/sd
                z[te]=v[te]@beta
                coefficients.extend(dict(dataset=dataset,method=name,fold=fold,term=term,sd=s,coefficient=b) for term,s,b in zip(terms,sd,beta))
            return z.round(12)

        def summarize(name,z):
            shifted=z-np.maximum.reduceat(z,start)[row_psm]
            at_max=shifted==0
            ties=np.add.reduceat(at_max.astype(int),start)
            lead=np.minimum.reduceat(np.where(at_max,np.arange(len(z)),len(z)),start)
            delta=-np.maximum.reduceat(np.where(np.arange(len(z))==lead[row_psm],-np.inf,shifted),start)
            def distribution(temp):
                p=np.exp(shifted/temp)
                return p/np.add.reduceat(p,start)[row_psm]
            logt=minimize_scalar(lambda t:-np.log(distribution(np.exp(t))[true[dev]].clip(1e-15)).mean(),bounds=(-5,6),method='bounded').x
            p=distribution(np.exp(logt))
            candidate=g.site.to_numpy()[lead]
            k=pd.DataFrame({K:ids,'dataset':dataset,'method':name,'fold':psm_folds,'prediction':np.where(ties==1,candidate,''),
                 'correct':(lead==true)&(ties==1),'unique_call':ties==1,'ties':ties,'margin':delta,'top_score':z[lead],
                 'top_p':p[lead],'entropy':-np.add.reduceat(p*np.log(p.clip(1e-15)),start)/np.log(n),
                 'competitive':np.add.reduceat((p[lead[row_psm]]-p<=.05).astype(int),start),'gap':p[lead]*(1-np.exp(-delta/np.exp(logt))),
                 'temperature':np.exp(logt)})
            results[name]=k
            out[name]=z
            calls.append(k)

        for name,terms in spec.items():
            if name=='C0':
                old_rank=old[old.method.eq(original)].set_index(K).loc[ids].reset_index()
                old_rank=old_rank.assign(dataset=dataset,method='C0')
                assert np.array_equal(old_rank.fold,psm_folds)
                results['C0']=old_rank
                calls.append(old_rank)
                out['C0']=archive[original].to_numpy()
            else:
                summarize(name,score(name,terms))
            print(dataset,name,round(results[name].loc[dev,'correct'].mean(),5),flush=True)
        for name in [original,enhanced]:
            a=old[old.method.eq(name)].set_index(K).loc[ids].reset_index()
            results[name]=a.assign(dataset=dataset)
            calls.append(results[name])
            out[name]=archive[name].to_numpy()
        ss=secondary[secondary.dataset.eq(dataset)]
        for name,group in ss.groupby('method'):
            group=group.set_index(K).loc[ids].reset_index()
            calls.append(group.assign(fold=psm_folds))
        singles=['CT','CP','CE']
        combos=list(CONFIGS)[1:]
        value={name:results[name].loc[dev,'correct'].mean() for name in results}
        s1=max(singles,key=lambda name:value[name])
        s2=max(combos,key=lambda name:(value[name],-len(CONFIGS[name])))
        for name,tag in [(s1,'S1'),(s2,'S2'),('CTPE','S3'),(enhanced,'S4'),('C0','S0')]:
            selection.append(dict(dataset=dataset,strategy=tag,method=name,development_accuracy=value[name]))
        crossings=[]
        for condition in ['Theory limitation','Experimental limitation','Original ambiguity','Source conflict']:
            membership=frozen[condition].to_numpy(bool)
            a,b=dev&membership,dev&~membership
            for i,left in enumerate(singles):
                for right in singles[i+1:]:
                    gain=results[left].correct.astype(int)-results[right].correct
                    hi,lo=gain[a].mean(),gain[b].mean()
                    qualifying=(min(a.sum(),b.sum())>=100 and min(frozen.loc[a,CLUSTER].nunique(),frozen.loc[b,CLUSTER].nunique())>=5
                                and np.isfinite(hi) and np.isfinite(lo) and hi*lo<0 and min(abs(hi),abs(lo))>=.01)
                    screen.append(dict(dataset=dataset,condition=condition,left=left,right=right,dev_high_n=a.sum(),dev_low_n=b.sum(),high_difference=hi,low_difference=lo,qualifying=qualifying))
                    if qualifying:
                        crossings.append(condition)
        if crossings:
            # A single fixed interaction design. Condition gates and source summaries have defined meanings.
            interactions=[]
            for name,tag,term in [('Theory limitation','T','MT_specific'),('Experimental limitation','E','ME_specific'),
                                  ('Original ambiguity','P','B_p3_shared'),('Source conflict','T','MT_specific'),
                                  ('Source conflict','P','MP_specific'),('Source conflict','E','ME_specific')]:
                feature=f'gate_{name.replace(" ","_")}_{tag}'
                g[feature]=g[term].to_numpy()*frozen[name].to_numpy()[row_psm]
                interactions.append(feature)
            spec['Conditional']=spec['CTPE']+interactions
            summarize('Conditional',score('Conditional',spec['Conditional']))
            selection.append(dict(dataset=dataset,strategy='Conditional',method='Conditional',development_accuracy=results['Conditional'].loc[dev,'correct'].mean()))
        all_scores.append(out)
        spec_export[dataset]=spec
    pd.concat(calls,ignore_index=True).to_parquet(ROOT/'matched_information_configurations/psm_calls.parquet',index=False)
    pd.concat(all_scores,ignore_index=True).to_parquet(ROOT/'matched_information_configurations/candidate_scores.parquet',index=False)
    pd.concat(condition_rows,ignore_index=True).to_parquet(ROOT/'source_condition_interactions/conditions.parquet',index=False)
    save(coefficients,'matched_information_configurations/coefficients.csv')
    save(selection,'conditional_information_selection/development_selection.csv')
    save(screen,'conditional_information_selection/development_screen.csv')
    save(thresholds,'source_condition_interactions/thresholds.csv')
    (ROOT/'matched_information_configurations/design.json').write_text(json.dumps(spec_export,indent=2))


if __name__=='__main__':
    main()
