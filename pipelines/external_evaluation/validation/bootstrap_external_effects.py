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
from pipelines.external_evaluation.validation.rank_external_features import MODIFIERS

class Boot:
    def __init__(self, g):
        self.index, names = pd.factorize(g[CLUSTER],sort=True)
        n=len(names)
        self.w=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),NBOOT).astype(float)

    def calc(self, values, mask):
        v=np.asarray(values,float).reshape(len(self.index),-1)
        m=np.asarray(mask,bool)
        idx=self.index[m]
        den=np.bincount(idx,minlength=self.w.shape[1])
        n=m.sum()
        k=np.count_nonzero(den)
        value=v[m].mean(0) if n else np.full(v.shape[1],np.nan)
        if n<30 or k<5:
            return value,np.full((2,len(value)),np.nan),None
        a=np.zeros((len(den),v.shape[1]))
        np.add.at(a,idx,v[m])
        draws=self.w@np.c_[a,den]
        den=draws[:,-1:]
        dist=np.divide(draws[:,:-1],den,out=np.full_like(draws[:,:-1],np.nan),where=den>0)
        return value,np.nanpercentile(dist,[2.5,97.5],axis=0),dist


def summary(boot,g,left,right,mask,**info):
    base=left.correct.to_numpy(bool)
    new=right.correct.to_numpy(bool)
    ambiguity=g.i0_ambiguous.to_numpy(bool)
    rescue=~base&new
    damage=base&~new
    measure=np.c_[base,new,new.astype(int)-base,rescue,damage]
    value,ci,_=boot.calc(measure,mask)
    clear=right.unique_call.to_numpy(bool)&right.gap.gt(.05).to_numpy()
    baseline_clear=left.unique_call.to_numpy(bool)&left.gap.gt(.05).to_numpy()
    correct_resolution=clear&new
    incorrect_resolution=clear&~new
    a=mask&ambiguity
    cc,ci2,_=boot.calc(np.c_[correct_resolution,incorrect_resolution,correct_resolution.astype(int)-(baseline_clear&base),incorrect_resolution.astype(int)-(baseline_clear&~base)],a)
    r=dict(**info,n=mask.sum(),clusters=g.loc[mask,CLUSTER].nunique(),rescue=rescue[mask].sum(),damage=damage[mask].sum(),net=int(rescue[mask].sum()-damage[mask].sum()),
           ambiguity_n=a.sum(),correct_resolution=correct_resolution[a].sum(),incorrect_resolution=incorrect_resolution[a].sum())
    for names,vals,c in [(('original_accuracy','enhanced_accuracy','gain','rescue_rate','damage_rate'),value,ci),(('correct_resolution_rate','incorrect_resolution_rate','correct_resolution_change','incorrect_resolution_change'),cc,ci2)]:
        for i,name in enumerate(names):
            r.update({name:vals[i],name+'_lo':c[0,i],name+'_hi':c[1,i]})
    return r


def main():
    z=read(ROOT/'matched_information_configurations/psm_calls.parquet').query('fold < 0')
    states=read(ROOT/'source_condition_interactions/conditions.parquet').query("partition == 'held_out'")
    linked=read(ROOT/'figure3_figure4_linkage/verified_psm_linkage.parquet').set_index(K)
    spec=pd.read_csv(ROOT/'conditional_information_selection/development_selection.csv')
    effects,marginal,interactions,representation,links,strategies=[],[],[],[],[],[]
    for d,g in states.groupby('dataset'):
        g=g.sort_values(K).reset_index(drop=True)
        calls={n:v.set_index(K).loc[g[K]] for n,v in z[z.dataset.eq(d)].groupby('method')}
        b=Boot(g)
        full=np.ones(len(g),bool)
        masks={'Overall':full,**{k:g.group.eq(k).to_numpy() for k in g.group.unique()}}
        for condition in MODIFIERS:
            masks.update({condition:g[condition].to_numpy(bool),condition+' (complement)':~g[condition].to_numpy(bool)})
        for level,mask in masks.items():
            for n in calls:
                effects.append(summary(b,g,calls['C0'],calls[n],mask,dataset=d,condition=level,model=n,reference='C0'))
        for source in 'TPE':
            for n,sources in CONFIGS.items():
                if source in sources:
                    continue
                plus=next(k for k,v in CONFIGS.items() if set(v)==set(sources)|{source})
                for name,mask in masks.items():
                    marginal.append(summary(b,g,calls[n],calls[plus],mask,dataset=d,source=source,reference=n,model=plus,condition=name))
        primary={'Theory limitation':('C0','CT'),'Experimental limitation':('C0','CE'),'Mass-indistinguishable pair':('CP_mass','CP'),
                 'Weak evidence':('C0','CTPE'),'Original ambiguity':('CT','CP'),'Source conflict':('CTPE_union','CTPE')}
        for cond,(a,c) in primary.items():
            val=calls[c].correct.to_numpy(int)-calls[a].correct.to_numpy(int)
            member=masks[cond]
            a0,a1,dist0=b.calc(val,member)
            b0,b1,dist1=b.calc(val,~member)
            delta=float(a0[0]-b0[0]); lo=hi=p=np.nan
            if dist0 is not None and dist1 is not None:
                draws=(dist0-dist1).ravel(); draws=draws[np.isfinite(draws)]
                lo,hi=np.percentile(draws,[2.5,97.5]); p=(1+(np.abs(draws-delta)>=abs(delta)-1e-15).sum())/(len(draws)+1)
            interactions.append(dict(dataset=d,condition=cond,reference=a,model=c,n_state=member.sum(),n_complement=(~member).sum(),
                                     clusters_state=g.loc[member,CLUSTER].nunique(),clusters_complement=g.loc[~member,CLUSTER].nunique(),
                                     state_gain=a0[0],complement_gain=b0[0],interaction=delta,lo=lo,hi=hi,p=p))
        for a,c in [('CTPE_union','CTPE'),('CP_mass','CP'),('CTPE_mass','CTPE')]:
            for level,mask in masks.items():
                representation.append(summary(b,g,calls[a],calls[c],mask,dataset=d,reference=a,model=c,condition=level))
        p=linked.loc[g[K]]
        for a,c in [('C0',n) for n in CONFIGS if n!='C0']+[('CTE','CTPE'),('CTPE_union','CTPE'),('CTPE_mass','CTPE'),MATCHED[d]]:
            code=sum(w for w,s in [(1,'T'),(2,'P'),(4,'E')] if s in CONFIGS.get(c,'TPE'))
            layers={key:p[f'transition{code}'].eq(key).to_numpy() for key in p[f'transition{code}'].unique()}
            layers.update({'Partial candidate-pair recovery':(p[f'resolved_new_pairs{code}'].gt(0)&p[f'u{code}'].eq(0)).to_numpy(),
                'Reinforced candidate-pair support':p[f'reinforced_pairs{code}'].gt(0).to_numpy(),
                'Favorable added peak direction':(p[f'gap{code}']-p.gap0).gt(0).to_numpy(),
                'Adverse added peak direction':(p[f'gap{code}']-p.gap0).lt(0).to_numpy(),
                'TE to TPE loss':p.TE_to_TPE_loss.to_numpy(),'TE distinction retained':p.TE_distinction_retained.to_numpy(),
                'TPE indistinguishable, intensity evaluable':(p.u7.eq(0)&p.intensity_evaluable.gt(0)).to_numpy(),
                'TE to TPE loss complement':(~p.TE_to_TPE_loss).to_numpy()})
            for level,mask in layers.items():
                links.append(summary(b,g,calls[a],calls[c],mask,dataset=d,reference=a,model=c,condition=level))
        sub=spec[spec.dataset.eq(d)].set_index('strategy').method.to_dict()
        for name,n in sub.items():
            for level,mask in {k:v for k,v in masks.items() if k=='Overall' or k in g.group.unique()}.items():
                strategies.append(summary(b,g,calls['C0'],calls[n],mask,dataset=d,reference='C0',model=n,strategy=name,condition=level))
                if name=='Conditional':
                    for comp in ('S1','S2','S3','S4'):
                        strategies.append(summary(b,g,calls[sub[comp]],calls[n],mask,dataset=d,reference=sub[comp],model=n,strategy=name+' vs '+comp,condition=level))
    save(effects,'tables/performance_by_condition.csv')
    save(marginal,'conditional_marginal_contributions/paired_marginals.csv')
    s=pd.DataFrame(interactions)
    good=s.p.dropna().sort_values()
    s.loc[good.index,'p_holm']=np.minimum(1,np.maximum.accumulate(good*(len(s)-np.arange(len(good)))))
    save(s,'source_condition_interactions/primary_interactions.csv')
    save(representation,'information_representation/paired_effects.csv')
    save(links,'figure3_figure4_linkage/mechanism_effects.csv')
    save(strategies,'conditional_information_selection/paired_performance.csv')
    print('Effect tables written',flush=True)

if __name__=='__main__':
    main()
