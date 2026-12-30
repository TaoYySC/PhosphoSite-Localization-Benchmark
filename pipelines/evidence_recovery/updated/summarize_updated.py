"""Summarize paired-state recovery, audit transitions, and render individual figures."""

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
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

ROOT=DATA / "Figure3_Figure4_TP_Definitions/Figure3_Updated"
SOURCE=ROOT/'source_data'
ORDER=['Baseline','T','P','E','TP','TE','PE','TPE']
STATES=['No observed SDIs','Insufficient or ambiguous','True-supported','Alternative-supported']
COLORS=['#A8ADB3','#D7E4EF','#145A87','#BB5719']
ROUTES={'Baseline':'#525A68','T':'#3572A6','P':'#8962A9','E':'#388A81','TP':'#76628B','TE':'#4A7C7F','PE':'#697E83','TPE':'#525A68'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'font.weight':'normal','axes.titleweight':'normal',
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.7})
RNG=np.random.default_rng(20261216)


def save(ax,name,dataset,folder):
    ax.set_title(dataset)
    for extension in ['pdf','png']:
        ax.figure.savefig(ROOT/folder/f'{name}_{dataset}.{extension}',dpi=600,facecolor='white')
    plt.close(ax.figure)


def output(name,rows):
    rows.to_csv(ROOT/'tables'/f'{name}.tsv',sep='\t',index=False)


def estimate(group,num,den):
    grouped=group[['family']].assign(num=np.asarray(num,dtype=int),den=np.asarray(den,dtype=int)).groupby('family').sum()
    n,d=grouped.sum()
    point=n/d if d else np.nan
    if d<30 or (grouped.den>0).sum()<5:
        return int(n),int(d),point,np.nan,np.nan
    arr=grouped.to_numpy()
    draws=[]
    for _ in range(20):
        sim=arr[RNG.integers(len(arr),size=(100,len(arr)))].sum(axis=1)
        valid=sim[:,1]>0
        draws.extend(sim[valid,0]/sim[valid,1])
    low,high=np.quantile(draws,[.025,.975])
    return int(n),int(d),point,low,high


def summary(frame,errors,shifts,peaks):
    record=[]
    validation=[]
    matrices=[]
    water=[]
    recovery=[]
    overlap=[]
    intersections=[]
    quality=[]
    for dataset,sub in frame.groupby('dataset'):
        for endpoint in ['distinguishability','true_supported']:
            if endpoint=='distinguishability':
                start=sub.baseline_distinguishable
                end=sub.distinguishable
            else:
                start=sub.baseline_state.eq(2)
                end=sub.state.eq(2)
            flags=sub.assign(gain=~start&end).pivot(index=['psm_id','isomer_pair_id'],columns='strategy',values='gain')
            any_single=flags[['T','P','E']].any(axis=1)
            tpe=flags.TPE
            water.append((dataset,endpoint,int(any_single.sum()),int((any_single&~tpe).sum()),
                          int((~any_single&tpe).sum()),int(tpe.sum()),int((start&~end&sub.strategy.eq('TPE')).sum())))
            sets={code:set(flags.index[flags[code]]) for code in ['T','P','E']}
            if endpoint=='true_supported':
                patterns=flags[['T','P','E']].to_numpy(dtype=int)@np.array([1,2,4])
                intersections.extend((dataset,i,int((patterns==i).sum())) for i in range(8))
                q=peaks[peaks.dataset.eq(dataset)]
                base_peaks=q[q.strategy.eq('Baseline')]
                for kind,cols in [('physical_peak',['psm_id','peak_id']),('side_cleavage',['psm_id','isomer_pair_id','side','cleavage'])]:
                    orig=set(map(tuple,base_peaks[cols].to_numpy()))
                    found={code:set(map(tuple,q.loc[q.strategy.eq(code),cols].to_numpy()))-orig for code in ['T','P','E']}
                    for a,b in [('T','P'),('T','E'),('P','E')]:
                        union=found[a]|found[b]
                        overlap.append((dataset,kind,a,b,len(found[a]&found[b]),len(union),len(found[a]&found[b])/len(union) if union else np.nan))
                for a,b in [('T','P'),('T','E'),('P','E')]:
                    union=sets[a]|sets[b]
                    overlap.append((dataset,'true_supported_pair',a,b,len(sets[a]&sets[b]),len(union),len(sets[a]&sets[b])/len(union) if union else np.nan))
        for code,group in sub.groupby('strategy'):
            bg=shifts[(shifts.dataset.eq(dataset)) & shifts.strategy.eq(code.replace('E',''))]
            nontrue=group.baseline_state.ne(2)
            gain=nontrue & group.state.eq(2)
            loss=~nontrue & group.state.ne(2)
            new_dist=~group.baseline_distinguishable & group.distinguishable
            truth_rate=estimate(group,gain,nontrue)
            dist_rate=estimate(group,new_dist,~group.baseline_distinguishable)
            for endpoint,metrics in [('true_supported',truth_rate),('distinguishability',dist_rate)]:
                record.append((dataset,code,endpoint,*metrics))
            retention=(~nontrue & group.state.eq(2)).sum()
            recovery.append((dataset,code,len(group),group.psm_id.nunique(),int(gain.sum()),int(loss.sum()),
                 int(gain.sum()-loss.sum()),int(nontrue.sum()),int((~nontrue).sum()),int(retention),
                 int(group.newly_matched_physical_peaks.sum()),int(group.new_sd_peak_assignments.sum()),int(group.new_side_cleavages.sum())))
            mat=pd.crosstab(group.baseline_state,group.state).reindex(index=range(4),columns=range(4),fill_value=0)
            assert np.array_equal(mat.sum(axis=1),group.baseline_state.value_counts().reindex(range(4),fill_value=0))
            assert np.array_equal(mat.sum(axis=0),group.state.value_counts().reindex(range(4),fill_value=0))
            matrices.extend((dataset,code,i,j,int(mat.loc[i,j])) for i in range(4) for j in range(4))
            target=group.new_sd_peak_assignments.gt(0)
            for label,source in [('Target',target),('Shifted',bg.new_sd_peak_assignments.gt(0))]:
                if code!='Baseline':
                    quality.append((dataset,code,label,int(source.sum()),len(source),source.mean() if len(source) else (0 if code=='E' else np.nan)))
            for label,selection in [('Original',group.state.ge(2)),('Stricter',group.strict_called)]:
                for metric,num,den in [('accuracy',selection&group.state.eq(2),selection),('coverage',selection,np.ones(len(group),dtype=bool))]:
                    validation.append((dataset,code,label,metric,*estimate(group,num,den)))
                for fold,data in group.assign(called=selection,correct=selection&group.state.eq(2)).groupby('fold'):
                    validation.append((dataset,code,label,f'fold_{fold}_accuracy',int(data.correct.sum()),int(data.called.sum()),
                                       data.correct.sum()/data.called.sum() if data.called.any() else np.nan,np.nan,np.nan))
    rates=pd.DataFrame(record,columns=['dataset','strategy','endpoint','n','denominator','rate','low','high'])
    validation=pd.DataFrame(validation,columns=['dataset','strategy','rule','metric','n','denominator','estimate','low','high'])
    matrices=pd.DataFrame(matrices,columns=['dataset','strategy','baseline_state','expanded_state','n'])
    water=pd.DataFrame(water,columns=['dataset','endpoint','any_single','lost_after_joint','joint_only','final_joint','baseline_lost'])
    assert (water.any_single-water.lost_after_joint+water.joint_only).eq(water.final_joint).all()
    recover=pd.DataFrame(recovery,columns=['dataset','strategy','pairs','unique_psms','gained','lost','net_gain','original_nontrue','original_true',
                         'retained','matched_physical_peak_pair_instances','new_sdi_peak_pair_instances','new_side_cleavage_pair_instances'])
    recover['recovery_rate']=recover.gained/recover.original_nontrue
    recover['retention_rate']=recover.retained/recover.original_true
    recover['net_gain_fraction']=recover.net_gain/recover.pairs
    peak_counts=peaks[['dataset','strategy','psm_id','peak_id']].drop_duplicates().groupby(['dataset','strategy']).size()
    recover['distinct_sdi_physical_peaks']=recover.set_index(['dataset','strategy']).index.map(peak_counts).fillna(0).astype(int)
    recover.loc[recover.strategy.eq('Baseline'),'distinct_sdi_physical_peaks']=0
    for expanded,src in [('TE','T'),('PE','P'),('TPE','TP')]:
        recover.loc[recover.strategy.eq(expanded),'distinct_sdi_physical_peaks']=recover.loc[recover.strategy.eq(src),'distinct_sdi_physical_peaks'].to_numpy()
    by_method=errors.merge(frame,on=['dataset','psm_id','isomer_pair_id'],validate='m:m')
    by_method=by_method.groupby(['dataset','Method','strategy','baseline_state','state']).size().rename('n').reset_index()
    overlap=pd.DataFrame(overlap,columns=['dataset','identity','source_a','source_b','intersection','union','jaccard'])
    intersections=pd.DataFrame(intersections,columns=['dataset','pattern','n'])
    quality=pd.DataFrame(quality,columns=['dataset','strategy','type','n','denominator','rate'])
    quality.loc[quality.strategy.eq('E')&quality.type.eq('Shifted'),'denominator']=quality.loc[quality.strategy.eq('E')&quality.type.eq('Target'),'denominator'].to_numpy()*4
    for name,data in [('recovery_rates',rates),('recovery_summary',recover),('validation',validation),('transitions',matrices),
                      ('waterfalls',water),('jaccard',overlap),('upset',intersections),('matching_controls',quality),('method_error_transitions',by_method)]:
        output(name,data)
    return rates,validation,matrices,water,recover,overlap,intersections,quality


def plot(data,peaks):
    rates,validation,matrices,water,recover,overlap,intersections,quality=data
    for dataset in rates.dataset.unique():
        def select(table):
            return table.loc[table.dataset.eq(dataset)]
        for endpoint,folder in [('distinguishability','updated'),('true_supported','new')]:
            rows=select(rates).loc[lambda d:d.endpoint.eq(endpoint)].set_index('strategy').loc[ORDER[1:]]
            fig,ax=plt.subplots(figsize=(5.2,3.4),layout='constrained')
            y=np.arange(7)
            for i,r in enumerate(rows.itertuples()):
                if np.isfinite(r.rate):
                    ax.scatter(100*r.rate,i,color=ROUTES[r.Index],s=30)
                    if np.isfinite(r.low): ax.hlines(i,r.low*100,r.high*100,color=ROUTES[r.Index])
                    ax.annotate(f'{r.n:,} / {r.denominator:,}',(100*(r.high if np.isfinite(r.high) else r.rate),i),xytext=(6,0),textcoords='offset points',va='center',fontsize=8)
                else: ax.text(.1,i,'NA',va='center')
            ax.set(yticks=y,yticklabels=ORDER[1:],xlabel='Recovered pairs (%)',xlim=(0,max(2,100*rows.high.fillna(rows.rate).max()*1.45)))
            ax.invert_yaxis(); save(ax,f'recovery_{endpoint}',dataset,folder)
            r=select(water).loc[lambda d:d.endpoint.eq(endpoint)].iloc[0]
            retained=r.any_single-r.lost_after_joint
            fig,ax=plt.subplots(figsize=(4.9,3.3),layout='constrained')
            h=[r.any_single,r.lost_after_joint,r.joint_only,r.final_joint]
            b=[0,retained,retained,0]
            ax.bar(range(4),h,bottom=b,color=['#515866','#A64B4C','#287B77','#515866'],width=.62)
            for i,v in enumerate([r.any_single,retained,r.final_joint]): ax.plot([i+.31,i+.69],[v,v],ls=':',color='#515866')
            for i,v in enumerate(h): ax.text(i,b[i]+v,f'{v:+,}' if i==2 else (f'−{v:,}' if i==1 else f'{v:,}'),ha='center',va='bottom')
            ax.set(xticks=range(4),xticklabels=['Any single','Lost','Joint only','TPE'],ylabel='Recovered pairs',ylim=(0,max(2,max(np.array(h)+b)*1.22)))
            save(ax,f'integration_{endpoint}',dataset,folder)
        fig,ax=plt.subplots(figsize=(5.3,3.65),layout='constrained')
        combinations=select(intersections).set_index('pattern').loc[range(1,8),'n']
        bars=ax.bar(range(7),combinations,color=['#3572A6','#8962A9','#76628B','#388A81','#4A7C7F','#697E83','#525A68'])
        ax.bar_label(bars,fontsize=8,padding=2)
        span=max(2,combinations.max())
        for i,code in enumerate(range(1,8)):
            membership=np.array([bool(code&(1<<j)) for j in range(3)])
            coords=-span*np.array([.075,.155,.235])
            selected=coords[membership]
            ax.vlines(i,selected.min(),selected.max(),color='#525A68')
            ax.scatter([i]*3,coords,c=np.where(membership,'#525A68','#DADCE1'),s=14)
        ax.set(xticks=[],ylabel='Newly reference-supported pairs',ylim=(-span*.28,span*1.22))
        ax.set_yticks([*coords[::-1],*np.linspace(0,span,4)],['E','P','T',*[f'{v:,.0f}' for v in np.linspace(0,span,4)]])
        save(ax,'recovery_intersections',dataset,'updated')
        mt=select(matrices)
        heat=[]; totals=[]
        for code in ORDER:
            m=mt.loc[mt.strategy.eq(code)].pivot(index='baseline_state',columns='expanded_state',values='n').to_numpy()
            heat.append(m[:,2]/np.maximum(1,m.sum(axis=1))*100)
            totals.append(m.sum(axis=0))
            if code=='Baseline':continue
            fig,ax=plt.subplots(figsize=(5.1,4.1),layout='constrained')
            mesh=ax.pcolormesh(np.arange(5),np.arange(5),m,cmap='Blues',vmin=0,vmax=max(1,m.max()))
            meshbar=fig.colorbar(mesh,ax=ax,label='Pairs'); meshbar.solids.set_rasterized(False)
            for (i,j),n in np.ndenumerate(m): ax.text(j+.5,i+.5,f'{n:,}',ha='center',va='center',color='white' if n>m.max()*.65 else '#202B33')
            labels=['None','Insufficient','True','Alternative']
            ax.set(xticks=np.arange(4)+.5,xticklabels=labels,yticks=np.arange(4)+.5,yticklabels=labels,xlabel=code,ylabel='Baseline'); ax.invert_yaxis()
            save(ax,f'transitions_{code}',dataset,'new')
            if code not in ('T','P','TPE'):continue
            fig,ax=plt.subplots(figsize=(4.8,3.6),layout='constrained')
            normalized=m/m.sum(); lhs=np.r_[0,normalized.sum(axis=1).cumsum()[:-1]]; rhs=np.r_[0,normalized.sum(axis=0).cumsum()[:-1]]
            for i,j in np.ndindex(4,4):
                width=normalized[i,j]
                if not width:continue
                a,b=lhs[i],rhs[j]
                pts=[(0,a),(.5,a),(.5,b),(1,b),(1,b+width),(.5,b+width),(.5,a+width),(0,a+width),(0,a)]
                ax.add_patch(PathPatch(MplPath(pts,[1,4,4,4,2,4,4,4,79]),facecolor=COLORS[j],alpha=.7,edgecolor='white',linewidth=.4))
                lhs[i]+=width;rhs[j]+=width
            ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,1],xticklabels=['Baseline',code],ylabel='Fraction of pairs'); ax.spines['left'].set_visible(False);ax.set_yticks([])
            ax.legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=('Reference-supported' if s == 'True-supported' else s)) for s,c in zip(STATES,COLORS)],ncol=2,loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,fontsize=8)
            save(ax,f'evidence_flow_{code}',dataset,'new')
        fig,ax=plt.subplots(figsize=(6.2,3.6),layout='constrained')
        totals=np.asarray(totals); bottom=np.zeros(8)
        for i in [0,1,3,2]:
            fraction=100*totals[:,i]/totals.sum(axis=1)
            ax.bar(ORDER,fraction,bottom=bottom,color=COLORS[i],label=('Reference-supported' if STATES[i] == 'True-supported' else STATES[i])); bottom+=fraction
        ax.legend(ncol=2,bbox_to_anchor=(.5,-.13),loc='upper center',frameon=False,fontsize=8)
        ax.set(ylabel='Candidate pairs (%)',ylim=(0,100)); save(ax,'evidence_state_composition',dataset,'updated')
        fig,ax=plt.subplots(figsize=(5.4,3.6),layout='constrained')
        values=np.asarray(heat[1:]).T
        im=ax.pcolormesh(np.arange(8),np.arange(5),values,vmin=0,vmax=100,cmap='Blues')
        bar=fig.colorbar(im,ax=ax,label='Reference-supported (%)');bar.solids.set_rasterized(False)
        for (i,j),v in np.ndenumerate(values): ax.text(j+.5,i+.5,f'{v:.1f}',ha='center',va='center',color='white' if v>65 else '#202B33',fontsize=8)
        ax.set(xticks=np.arange(7)+.5,xticklabels=ORDER[1:],yticks=np.arange(4)+.5,yticklabels=[('Reference-supported' if s == 'True-supported' else s) for s in STATES],ylabel='Baseline evidence'); ax.invert_yaxis()
        save(ax,'recovery_by_baseline_state',dataset,'new')
        fig,ax=plt.subplots(figsize=(5.2,3.3),layout='constrained')
        rows=select(recover).set_index('strategy').loc[ORDER[1:]]
        ax.bar(rows.index,rows.gained,label='Gained',color=COLORS[2]);ax.bar(rows.index,-rows.lost,label='Lost',color=COLORS[3])
        ax.scatter(rows.index,rows.net_gain,marker='D',c='#232B33',label='Net gain',zorder=3,s=19)
        ax.axhline(0,color='#525A68',lw=.6);ax.set_ylabel('Reference-supported pairs');ax.legend(frameon=False)
        save(ax,'net_true_supported_gain',dataset,'new')
        for rule in ['Original','Stricter']:
            fig,ax=plt.subplots(figsize=(5,3.4),layout='constrained')
            vals=select(validation).loc[lambda d:d.rule.eq(rule)&d.metric.isin(['accuracy','coverage'])].pivot(index='strategy',columns='metric',values=['estimate','low','high'])
            for code in ORDER:
                r=vals.loc[code]; x,y=r['estimate'].loc[['coverage','accuracy']]*100
                ax.plot(100*r.loc[[('low','coverage'),('high','coverage')]], [y,y],color=ROUTES[code],lw=.8)
                ax.plot([x,x],100*r.loc[[('low','accuracy'),('high','accuracy')]],color=ROUTES[code],lw=.8)
                ax.scatter(x,y,color=ROUTES[code],label=code)
            ax.set(xlabel='Coverage (%)',ylabel='Pairwise accuracy (%)');ax.legend(frameon=False,ncol=4,fontsize=7)
            save(ax,f'accuracy_coverage_{rule.lower()}',dataset,'new')
        g=select(peaks).loc[lambda d:d.strategy.isin(['Baseline','T','P','E'])].drop_duplicates(['strategy','psm_id','peak_id'])
        for field,label,mode in [('TIC_percent','Peak intensity (% TIC)','log'),('ppm','Signed error (ppm)','linear')]:
            fig,ax=plt.subplots(figsize=(4.9,3.4),layout='constrained')
            for code,rows in g.groupby('strategy'):
                values=np.sort(rows[field].to_numpy()); ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',color=ROUTES[code],label=code)
            h,l=ax.get_legend_handles_labels();ax.legend(h+[plt.Line2D([],[],color='none')],l+['E · no new peaks'],frameon=False,fontsize=8)
            ax.set(xscale=mode,xlabel=label,ylabel='Cumulative fraction');save(ax,f'peak_quality_{field}',dataset,'new')
        fig,ax=plt.subplots(figsize=(4.9,3.4),layout='constrained')
        ctrl=select(quality).pivot(index='strategy',columns='type',values='rate').loc[['T','P','E']]*100
        ctrl.plot.bar(ax=ax,color=['#A8ADB3',COLORS[2]],rot=0)
        ax.set(xlabel='',ylabel='Pairs with ≥1 new SDI (%)');ax.legend(frameon=False)
        save(ax,'target_vs_shifted_matching',dataset,'new')
        for identity,rows in select(overlap).groupby('identity'):
            fig,ax=plt.subplots(figsize=(4.7,3.3),layout='constrained')
            bars=ax.bar(rows.source_a+'–'+rows.source_b,rows.jaccard.fillna(0),color=COLORS[2]);ax.bar_label(bars,labels=[f'{x:.3f}' if np.isfinite(x) else 'NA' for x in rows.jaccard])
            ax.set(ylim=(0,1.12),ylabel='Jaccard similarity');save(ax,f'overlap_{identity}',dataset,'new')


def main():
    frame=pd.read_parquet(SOURCE/'paired_states.parquet')
    errors=pd.read_parquet(SOURCE/'evaluated_method_errors.parquet')
    shifts=pd.read_parquet(SOURCE/'shift_controls.parquet')
    peaks=pd.read_parquet(SOURCE/'peak_evidence.parquet')
    plot(summary(frame,errors,shifts,peaks),peaks)
    examples=pd.read_json(SOURCE/'candidate_spectra.json')
    for (dataset,code),group in examples.groupby(['dataset','strategy']):
        r=group.iloc[0]
        fig,ax=plt.subplots(figsize=(5.4,3.2),layout='constrained')
        x=np.asarray(r.mz);y=np.asarray(r.intensity)/100
        ax.vlines(x,0,y,color='#9BA2AA',linewidth=.5)
        counts=0
        last=0
        for loc,side,ion in sorted(r.new_assignments,key=lambda z:-y[z[0]])[:4]:
            ax.vlines(x[loc],0,y[loc],color=COLORS[2 if side==0 else 3],linewidth=1.35)
            position=y[loc]+(.14 if counts%2 else .06)
            ax.annotate(ion,(x[loc],y[loc]),xytext=(x[loc],position),ha='center',fontsize=7)
            counts+=1
        ax.set(xlabel='Experimental m/z',ylabel='Relative intensity',ylim=(0,1.26))
        save(ax,f'spectrum_{code}',dataset,'updated')


if __name__=='__main__':
    main()
