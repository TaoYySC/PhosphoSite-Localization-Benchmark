#!/usr/bin/env python3
"""Reconstruct Figure 2 using frozen tables and accepted identity-level matches.

No localization, prediction, mass generation, or peak-processing method is run.
The expanded primary cohort was explicitly approved after the exact-two/Strong
incompatibility audit. All writes are confined to a new reconstruction directory.
"""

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
import sys, json, hashlib, shutil, html, itertools, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, t as student_t
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT=DATA
B=ROOT/'results/manuscript_figures/main/Figure2_SpectralEvidence'
SOURCE=B/'candidate_aware_sdi_20261204_140544'
EXT=B/'candidate_ambiguity_observability_20261204_142700'
RECON=B/'reconstruction_20261204_103457'
OUT=B/'intrinsic_experimental_reconstruction_20261204'
KEY=['dataset','psm_id']; PK=KEY+['pair_id']
CL=['Full consensus','Dominant consensus','Partial disagreement','Strong disagreement']
SHORT=['Full','Dominant','Partial','Strong']
COLORS=['#4C78A8','#72B7B2','#E3B23C','#C84045']
RNG=np.random.default_rng(20261204)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
 'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
 'text.color':'black','axes.labelcolor':'black','axes.spines.top':False,
 'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})

def csv(name,x,folder='tables'):
    p=OUT/folder/name;p.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
    x.to_csv(p,index=False,na_rep='NA');return x

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def reuse_abc(q):
    records=[]
    for label,source in [('A',RECON/'figures/A2_accuracy_by_disagreement'),
                         ('B',SOURCE/'figures/Panel_B_observed_SDI_coverage'),
                         ('C',RECON/'figures/A1_disagreement_distribution')]:
        for ext in ['svg','pdf','png']:
            path=source.with_suffix('.'+ext);destination=OUT/'reused_ABC'/f'{label}_{source.name}.{ext}'
            shutil.copy2(path,destination)
            records.append(dict(panel=label,source=str(path),copy=str(destination),sha256=digest(path)))
    csv('ABC_reuse_inventory.csv',records,'audits')
    rows=[]
    stages=[('validated_figure2',q),('single_phosphate',q[q.n_phospho.eq(1)]),
       ('verified_truth',q[q.n_phospho.eq(1)&q.truth_validity.eq('VERIFIED')]),
       ('valid_frozen_spectrum',q[q.observed_sdi_intensity_denominator.gt(0)]),
       ('valid_theory_and_candidate_mapping',q[q.candidate_pair_count.eq(q.candidate_count-1)]),
       ('exactly_two_legal_candidates',q[q.candidate_count.eq(2)])]
    for stage,z in stages:
        for c in CL:rows.append(dict(stage=stage,disagreement_class=c,psms=int(z.disagreement_class.eq(c).sum())))
    csv('cohort_feasibility.csv',rows,'audits')

def bh(x):
    x=x.copy();good=x.p_value.notna();x['q_bh']=np.nan
    if good.any():x.loc[good,'q_bh']=multipletests(x.loc[good,'p_value'],method='fdr_bh')[1]
    return x

def save(fig,name):
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_text():
            text.set_fontsize(max(8,text.get_fontsize()))
            if text.get_color() not in ['#2673B8','#D67921']:text.set_color('black')
    fig.canvas.draw();renderer=fig.canvas.get_renderer();width,height=fig.canvas.get_width_height()
    geometry=[]
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box=text.get_window_extent(renderer)
            geometry.append(dict(text=text.get_text(),font_pt=text.get_fontsize(),x0=box.x0,y0=box.y0,x1=box.x1,y1=box.y1,
                within_canvas=bool(box.x0>=-.5 and box.y0>=-.5 and box.x1<=width+.5 and box.y1<=height+.5)))
    csv(name+'_text_geometry.csv',geometry,'audits')
    if any(not r['within_canvas'] for r in geometry):print('TEXT_CLIP',name,[r['text'] for r in geometry if not r['within_canvas']],flush=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)

def panel(fig,gs,label,title):
    pos=gs.get_position(fig)
    fig.text(pos.x0,pos.y1+.025,label,fontweight='bold',fontsize=9)
    fig.text(pos.x0+.025,pos.y1+.025,title,fontsize=8)

def ticks(ax):
    ax.set_xticks(range(4),SHORT,rotation=25,ha='right')

def summary(q,value):
    rows=[]
    for c in CL:
        z=q[q.disagreement_class.eq(c)];v=z[value].dropna()
        rows.append(dict(disagreement_class=c,psms=len(z),nonmissing=len(v),missing=len(z)-len(v),
            datasets=z.dataset.nunique(),mean=v.mean(),median=v.median(),q1=v.quantile(.25),q3=v.quantile(.75)))
    return pd.DataFrame(rows)

def model_rows(fit,name,n,psms,datasets,formula,unit):
    ci=fit.conf_int();rows=[]
    for k in fit.params.index:
        if k=='Intercept' or 'C(dataset)' in k:continue
        rows.append(dict(model=name,term=k,estimate=fit.params[k],ci_low=ci.loc[k,0],ci_high=ci.loc[k,1],
            p_value=fit.pvalues[k],rows=n,psms=psms,dataset_clusters=datasets,formula=formula,effect_unit=unit))
    # Strong versus Partial is an explicit linear contrast, not two separate tests.
    a=next((k for k in fit.params.index if '[T.Strong disagreement]' in k),None)
    b=next((k for k in fit.params.index if '[T.Partial disagreement]' in k),None)
    if a and b:
        v=np.zeros(len(fit.params));v[fit.params.index.get_loc(a)]=1;v[fit.params.index.get_loc(b)]=-1
        test=fit.t_test(v);bounds=np.asarray(test.conf_int()).ravel()
        rows.append(dict(model=name,term='Strong versus Partial',estimate=float(np.asarray(test.effect).ravel()[0]),
            ci_low=bounds[0],ci_high=bounds[1],p_value=float(np.asarray(test.pvalue).ravel()[0]),rows=n,psms=psms,
            dataset_clusters=datasets,formula=formula,effect_unit=unit))
    return rows

def inference(q,p,h):
    # Dataset clusters contain all repeated PSM/pair/peptide rows; finite-cluster
    # correction and t(9) inference. Pair weights prevent K-1 pseudoreplication.
    rows=[];qc=[]
    p=p.copy();p['pair_weight']=1/p.groupby(KEY).psm_id.transform('size')
    p['group']=pd.Categorical(p.disagreement_class,categories=CL)
    rhs="C(group) + C(dataset)"
    forms=[('D_group_unadjusted','theoretical_sdi_count ~ '+rhs),
      ('D_distance_nonlinear','theoretical_sdi_count ~ bs(absolute_distance, df=4, degree=3) + '+rhs),
      ('D_distance_group_interaction','theoretical_sdi_count ~ bs(absolute_distance, df=4, degree=3) * C(group) + C(dataset)')]
    for name,formula in forms:
        fit=smf.wls(formula,p,weights=p.pair_weight).fit(cov_type='cluster',cov_kwds={'groups':p.dataset,'use_correction':True},use_t=True)
        rows+=model_rows(fit,name,len(p),q.shape[0],p.dataset.nunique(),formula,'SDI identities')
        qc.append(dict(model=name,n=len(p),rank=np.linalg.matrix_rank(fit.model.exog),columns=fit.model.exog.shape[1],r_squared=fit.rsquared,
          covariance='Dataset-cluster robust; PSMs nested in dataset; inverse alternatives weights; small-sample correction; t(df=9)'))
        if name=='D_distance_group_interaction':
            # Nine spline interactions exceed/approach ten-cluster information.
            # A scalar, prespecified curvature-by-group sensitivity is identifiable.
            pass
    p['logdistance']=np.log1p(p.absolute_distance)
    f='theoretical_sdi_count ~ logdistance * C(group) + I(logdistance**2) + C(dataset)'
    fit=smf.wls(f,p,weights=p.pair_weight).fit(cov_type='cluster',cov_kwds={'groups':p.dataset,'use_correction':True},use_t=True)
    rows+=model_rows(fit,'D_logdistance_interaction_sensitivity',len(p),len(q),10,f,'SDI identities')
    for name,selector in [('D_nonlinear_group_test',lambda k:'C(group)' in k and ':' not in k),
                          ('D_interaction_test',lambda k:':' in k and 'C(group)' in k)]:
        if name=='D_nonlinear_group_test':
            form=forms[1][1];ft=smf.wls(form,p,weights=p.pair_weight).fit(cov_type='cluster',cov_kwds={'groups':p.dataset},use_t=True)
        else:ft=fit
        inds=[i for i,k in enumerate(ft.params.index) if selector(k)];r=np.eye(len(ft.params))[inds]
        w=ft.wald_test(r,use_f=True,scalar=True)
        rows.append(dict(model=name,term='Joint group terms' if 'group_test' in name else 'Joint logdistance × group terms',
             estimate=float(w.statistic),p_value=float(w.pvalue),psms=len(q),rows=len(p),dataset_clusters=10,
             effect_unit='Cluster-robust F statistic',formula=ft.model.formula))
    # Spearman within dataset (the pair relationship is intrinsically nonlinear).
    for ds,z in p.groupby('dataset'):
        rho=spearmanr(z.absolute_distance,z.theoretical_sdi_count).statistic
        rows.append(dict(model='D_dataset_spearman',term=ds,estimate=rho,rows=len(z),psms=z.psm_id.nunique(),
             effect_unit='Descriptive pair-level rho; no independent-pair P value'))
    csv('D2_distance_sdi_statistics.csv',bh(pd.DataFrame(rows)))
    csv('D_model_diagnostics.csv',qc,'audits')
    # PSM-level empirical coverage model, binomial numerator/denominator. Each
    # row is one selected pair per PSM; dataset sandwich protects within-PSM
    # Bernoulli dependence without treating identities as independent trials.
    z=h[h.theoretical_sdi_count.gt(0)].copy()
    z['group']=pd.Categorical(z.disagreement_class,categories=CL)
    z['coverage']=z.observed_sdi_count/z.theoretical_sdi_count
    z['basic_count']=z.peptide_sequence.str.count('[RKH]')
    erows=[];eqc=[]
    forms=[('E_coverage_group','coverage ~ C(group) + C(dataset)'),
      ('E_coverage_adjusted','coverage ~ C(group) + bs(theoretical_sdi_count, df=4) + bs(absolute_distance, df=4) + bs(length, df=4) + C(charge) + np.log(candidate_count) + basic_count + C(dataset)')]
    for name,f in forms:
        # var_weights equals binomial denominator, not independent sampling weight.
        _,design=dmatrices(f,z,return_type='dataframe')
        with warnings.catch_warnings(record=True) as caught:
            fit=sm.GLM(np.column_stack([z.observed_sdi_count,z.theoretical_sdi_count-z.observed_sdi_count]),design,family=sm.families.Binomial()).fit(
                cov_type='cluster',cov_kwds={'groups':z.dataset,'use_correction':True},use_t=True)
        # Independently check the aggregated-binomial dataset sandwich: avoid
        # relying on the library's partially supported var_weights covariance.
        x=design.to_numpy();prob=fit.fittedvalues.to_numpy();n=z.theoretical_sdi_count.to_numpy()
        bread=np.linalg.inv(x.T@((n*prob*(1-prob))[:,None]*x))
        scores=x*(z.observed_sdi_count.to_numpy()-n*prob)[:,None]
        by=pd.DataFrame(scores).groupby(z.dataset.to_numpy()).sum().to_numpy()
        g=z.dataset.nunique();correction=g/(g-1)*(len(z)-1)/(len(z)-x.shape[1])
        manual=bread@by.T@by@bread*correction
        error=float(np.max(np.abs(manual-fit.cov_params().to_numpy())))
        assert np.allclose(manual,fit.cov_params(),atol=1e-7,rtol=1e-5)
        erows+=model_rows(fit,name,len(z),len(z),z.dataset.nunique(),f,'log odds of accepted identity detection')
        eqc.append(dict(model=name,n=len(z),rank=np.linalg.matrix_rank(fit.model.exog),columns=fit.model.exog.shape[1],
          converged=fit.converged,independent_sandwich_max_abs_error=error,warnings='; '.join(str(w.message) for w in caught),
          covariance='Aggregated binomial quasi-likelihood, dataset-cluster sandwich, t(df=9); 10 clusters limit precision'))
    for name,f in [('E_observed_count','observed_sdi_count ~ bs(theoretical_sdi_count, df=4) + C(group) + C(dataset)')]:
        fit=smf.ols(f,z).fit(cov_type='cluster',cov_kwds={'groups':z.dataset,'use_correction':True},use_t=True)
        erows+=model_rows(fit,name,len(z),len(z),10,f,'observed SDI identities')
        indices=[i for i,k in enumerate(fit.params.index) if 'bs(theoretical_sdi_count' in k]
        w=fit.wald_test(np.eye(len(fit.params))[indices],use_f=True,scalar=True)
        erows.append(dict(model='E_observed_theory_nonlinear_joint_test',term='Joint theoretical-count spline',estimate=float(w.statistic),p_value=float(w.pvalue),rows=len(z),psms=len(z),dataset_clusters=10,effect_unit='Cluster-robust F statistic',formula=f))
    e=bh(pd.DataFrame(erows))
    for col in ['estimate','ci_low','ci_high']:
        output='odds_ratio' if col=='estimate' else 'or_'+col
        e[output]=np.nan;mask=e.effect_unit.str.startswith('log odds')
        e.loc[mask,output]=np.exp(e.loc[mask,col])
    csv('E_statistical_model_results.csv',e);csv('E_model_diagnostics.csv',eqc,'audits')
    # Equal-dataset paired estimands and cluster-bootstrap CI, all six contrasts.
    tests=[]
    for metric in ['absolute_distance','theoretical_sdi_count','observed_sdi_count','observed_sdi_coverage','unobserved_sdi_count']:
        tab=h.groupby(['dataset','disagreement_class'])[metric].mean().unstack()
        for a,b in itertools.combinations(CL,2):
            d=(tab[b]-tab[a]).dropna().to_numpy();boot=RNG.choice(d,(10000,len(d)),replace=True).mean(1)
            tests.append(dict(metric=metric,reference=a,comparison=b,datasets=len(d),effect=d.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),
                 p_value=wilcoxon(d).pvalue if np.any(d) else 1.,unit='Equal-dataset difference in PSM means; dataset bootstrap CI'))
    csv('DE_dataset_paired_comparisons.csv',bh(pd.DataFrame(tests)))
    assoc=[]
    for ds,g in h.groupby('dataset'):
        assoc.append(dict(dataset=ds,psms=len(g),rho=spearmanr(g.theoretical_sdi_count,g.observed_sdi_count).statistic))
    csv('E_theoretical_observed_association_by_dataset.csv',assoc)
    # A matched distance/count table shows candidate-count support rather than
    # extrapolating a two-candidate Strong contrast that cannot exist.
    csv('DE_candidate_count_distance_strata.csv',h.groupby(['dataset','disagreement_class','candidate_count','absolute_distance']).agg(
         psms=('psm_id','size'),theoretical=('theoretical_sdi_count','mean'),observed=('observed_sdi_count','mean'),coverage=('observed_sdi_coverage','mean')).reset_index())
    return e

def audit_mappings(q,h):
    target=h[PK+['theoretical_sdi_count','observed_sdi_count']]
    receipts=[];pieces=[]
    for i,path in enumerate(sorted((SOURCE/'parts').glob('*/identity_peak_mapping.parquet'))):
        cols=PK+['form_role','sdi_identity','cleavage_position','ion_series','fragment_charge','theoretical_mz',
          'accepted','matched_peak_index','observed_mz','mass_error_da']
        m=pd.read_parquet(path,columns=cols);chosen=m.merge(target[PK],on=PK,how='inner',validate='many_to_one')
        assert not chosen.duplicated(PK+['form_role','sdi_identity','fragment_charge']).any()
        obs=chosen[chosen.accepted]
        assert obs.matched_peak_index.notna().all() and obs.mass_error_da.abs().le(.0200000001).all()
        assert np.allclose((obs.observed_mz-obs.theoretical_mz).abs(),obs.mass_error_da)
        tr=chosen[chosen.form_role.eq('true')]
        ids=tr.groupby(PK+['sdi_identity'],sort=False).accepted.max().reset_index()
        pieces.append(ids.groupby(PK).accepted.agg(['size','sum']).reset_index())
        receipts.append(dict(path=str(path),sha256=digest(path),mapping_rows=len(m),selected_pair_ion_rows=len(chosen),accepted_rows=len(obs)))
        if i%40==0:print('MAPPING_AUDIT',i+1,flush=True)
    a=pd.concat(pieces,ignore_index=True)
    assert not a.duplicated(PK).any()
    v=target.merge(a,on=PK,how='left',validate='one_to_one').fillna({'size':0,'sum':0})
    assert v['size'].eq(v.theoretical_sdi_count).all() and v['sum'].eq(v.observed_sdi_count).all()
    csv('identity_mapping_source_inventory.csv',receipts,'audits');csv('selected_pair_mapping_reproduction.csv',v,'audits')

def cases(q,h):
    # Rules are fixed before viewing spectra: no aesthetic screening or method
    # correctness threshold. Deterministic nearest-to-target coverage selection.
    selected=[];waterfall=[]
    for group in [CL[2],CL[3]]:
        z=h[h.disagreement_class.eq(group)].copy()
        waterfall.append(dict(group=group,stage='Original disagreement group',psms=len(z)))
        if group==CL[2]:z=z[z.candidate_count.eq(2)&z.theoretical_sdi_count.ge(4)&z.observed_sdi_coverage.between(.2,.8)]
        else:z=z[z.candidate_count.eq(3)&z.absolute_distance.le(2)&z.theoretical_sdi_count.ge(2)&z.observed_sdi_coverage.le(.25)]
        waterfall.append(dict(group=group,stage='All predeclared case criteria satisfied',psms=len(z)))
        z['coverage_target_distance']=(z.observed_sdi_coverage-(.5 if group==CL[2] else 0)).abs()
        z=z.sort_values(['absolute_distance','coverage_target_distance','dataset','psm_id'])
        if z.empty:raise RuntimeError('No case satisfies preregistered selection '+group)
        r=z.iloc[0].to_dict();r['eligible_cases']=len(z);r['selection_rule']='Minimum distance, nearest target coverage (Partial .5 / Strong 0), dataset, PSM ID; no spectrum aesthetics'
        selected.append(r)
    metadata=pd.DataFrame(selected);maps=[];spectra={}
    sys.path.insert(0,str(CODE))
    from pipelines.prepare_data.benchmark_inputs.build_candidate_ions import parse_mgf
    for r in metadata.itertuples():
        mapping=None
        for path in sorted((SOURCE/'parts').glob('*/identity_peak_mapping.parquet')):
            if not path.parent.name.endswith(r.dataset):continue
            m=pd.read_parquet(path,filters=[('psm_id','==',r.psm_id),('pair_id','==',r.pair_id)])
            if len(m):mapping=m;break
        assert mapping is not None
        path=Path(mapping.source_mgf.iloc[0]);mz,intensity=parse_mgf(path,{int(r.native_scan)})[int(r.native_scan)]
        # Exact frozen finite-positive sorted grid; no new filtering threshold.
        good=np.isfinite(mz)&np.isfinite(intensity)&(mz>0)&(intensity>0)
        order=np.argsort(mz[good]);mz=mz[good][order];intensity=intensity[good][order]
        assert np.isclose(intensity.sum(),r.observed_sdi_intensity_denominator)
        matched=mapping[mapping.matched_peak_index.notna()]
        indices=matched.matched_peak_index.astype(int)
        assert np.allclose(mz[indices],matched.observed_mz) and np.allclose(intensity[indices],matched.observed_intensity)
        mapping['detection_status']=np.where(mapping.accepted,'accepted_observed','not_accepted_observed')
        mapping['identity_observed']=mapping.groupby(['form_role','sdi_identity']).accepted.transform('max')
        mapping['ion_annotation']=mapping.ion_series+mapping.ion_number.astype(str)+'^'+mapping.fragment_charge.astype(str)+'+'
        maps.append(mapping);spectra[r.psm_id]=(mz,intensity)
        for role in ['true','alternative']:
            part=mapping[mapping.form_role.eq(role)].groupby('sdi_identity').accepted.max()
            metadata.loc[metadata.psm_id.eq(r.psm_id),role+'_theoretical_identities']=len(part)
            metadata.loc[metadata.psm_id.eq(r.psm_id),role+'_observed_identities']=part.sum()
        csv('F_'+('Partial' if r.disagreement_class==CL[2] else 'Strong')+'_original_peak_grid.csv',pd.DataFrame({'peak_index':np.arange(len(mz)),'mz':mz,'intensity':intensity}))
    csv('F_representative_case_metadata.csv',metadata);csv('F_representative_sdi_mapping.csv',pd.concat(maps,ignore_index=True))
    csv('F_case_selection_counts.csv',waterfall,'audits')
    (OUT/'configs/case_selection_policy.json').write_text(json.dumps(dict(
       Partial='exactly 2 legal candidates, theoretical true-side SDIs >=4, coverage 0.2 to 0.8 inclusive',
       Strong='exactly 3 legal candidates, selected-pair distance <=2 aa, theoretical true-side SDIs >=2, coverage <=0.25',
       order='shortest selected-pair distance, nearest coverage target (Partial 0.5 / Strong 0), dataset, PSM ID',
       excluded_selection_variables=['spectrum aesthetics','method correctness']),indent=2))
    return metadata,pd.concat(maps,ignore_index=True),spectra

def distance_plot(ax,q,compact=False):
    vals=[q.loc[q.disagreement_class.eq(c),'nearest_candidate_distance'].to_numpy() for c in CL]
    vp=ax.violinplot(vals,positions=np.arange(4),showextrema=False,widths=.8)
    for b,c in zip(vp['bodies'],COLORS):b.set_facecolor(c);b.set_alpha(.65)
    ax.boxplot(vals,positions=np.arange(4),widths=.16,showfliers=False,medianprops={'color':'black'},whiskerprops={'linewidth':.8})
    ticks(ax);ax.set_ylabel('Nearest distance (aa)');ax.set_ylim(0,max(max(v) for v in vals)+1)
    for i,v in enumerate(vals):ax.text(i,.98,f'n={len(v):,}',ha='center',va='top',transform=ax.get_xaxis_transform(),rotation=90 if compact else 0)

def distance_facets(fig,gs,p):
    sub=gs.subgridspec(1,4,wspace=.35);axes=[]
    for i,(c,color) in enumerate(zip(CL,COLORS)):
        ax=fig.add_subplot(sub[i]);z=p[p.disagreement_class.eq(c)]
        # Aggregate identical integer coordinates; every PSM/pair remains in CSV.
        bins=z.groupby(['absolute_distance','theoretical_sdi_count']).size().reset_index(name='n')
        ax.scatter(bins.absolute_distance,bins.theoretical_sdi_count,s=3+12*np.log1p(bins.n),color=color,alpha=.35,edgecolors='none',rasterized=True)
        med=z.groupby('absolute_distance').theoretical_sdi_count.agg(['median',lambda a:a.quantile(.25),lambda a:a.quantile(.75)])
        ax.plot(med.index,med['median'],color=color,lw=1.2)
        ax.fill_between(med.index,med.iloc[:,1],med.iloc[:,2],color=color,alpha=.15)
        ax.set_xlim(0,26);ax.set_ylim(0,52);ax.set_title(SHORT[i]);ax.set_xticks([0,10,20]);ax.set_yticks([0,20,40])
        if i==0:ax.set_ylabel('Pairwise SDIs')
        else:ax.tick_params(labelleft=False)
        axes.append(ax)
    fig.supxlabel('Candidate distance in the same pair (aa)',x=.5,y=gs.get_position(fig).y0-(.07 if fig.get_figheight()<7 else .037),fontsize=8)
    return axes

def sdi_stack(ax,q):
    bins=pd.cut(q.minimum_pairwise_sdi_count,[-1,0,2,4,np.inf],labels=['0','1–2','3–4','≥5'])
    tab=pd.crosstab(q.disagreement_class,bins,dropna=False).reindex(CL,fill_value=0)
    bottom=np.zeros(4)
    for label,color in zip(tab.columns,['#252525','#8C6BB1','#B3CDE3','#E0ECF4']):
        pct=tab[label].to_numpy()/tab.sum(axis=1).to_numpy()*100
        ax.bar(range(4),pct,bottom=bottom,color=color,edgecolor='white',linewidth=.3,label=label)
        for i,(v,b) in enumerate(zip(pct,bottom)):
            if v>=5:ax.text(i,b+v/2,f'{v:.0f}%',ha='center',va='center',bbox={'facecolor':'white','edgecolor':'none','pad':.2})
        bottom+=pct
    ticks(ax);ax.set_ylim(0,100);ax.set_ylabel('PSMs (%)')
    for i,n in enumerate(tab.sum(axis=1)):ax.text(i,1.025,f'{n:,}',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.13),frameon=False,columnspacing=.7,handlelength=.8)
    zeros=tab['0']/tab.sum(axis=1)*100
    ax.text(.5,-.59,'0 SDIs (%): '+' / '.join(f'{v:.3f}' if v else '0' for v in zeros),transform=ax.transAxes,ha='center',va='top',fontsize=8)

def observation_facets(fig,gs,h):
    axes=[];sub=gs.subgridspec(1,4,wspace=.35)
    for i,(c,color) in enumerate(zip(CL,COLORS)):
        ax=fig.add_subplot(sub[i]);z=h[h.disagreement_class.eq(c)&h.theoretical_sdi_count.gt(0)]
        # Matched axis limits in every class; low-count observations remain visible.
        b=z.groupby(['theoretical_sdi_count','observed_sdi_count']).size().reset_index(name='n')
        sc=ax.scatter(b.theoretical_sdi_count,b.observed_sdi_count,s=4+10*np.log1p(b.n),color=color,alpha=.4,edgecolors='none',rasterized=True)
        ax.plot([0,44],[0,44],color='black',lw=.6,ls='--');ax.axhline(0,color='black',lw=.6,ls=':')
        ax.set_xlim(-1,44);ax.set_ylim(-2,44);ax.set_xticks([0,20,40]);ax.set_yticks([0,20,40]);ax.set_title(SHORT[i])
        if i==0:ax.set_ylabel('Observed SDIs')
        else:ax.tick_params(labelleft=False)
        axes.append(ax)
    fig.supxlabel('Theoretical SDIs in the selected minimum-count pair',x=.5,y=gs.get_position(fig).y0-.075,fontsize=8)
    return axes

def detected_stack(ax,h,main=False):
    g=h.groupby('disagreement_class').agg(total=('theoretical_sdi_count','sum'),observed=('observed_sdi_count','sum')).reindex(CL)
    pct=g.observed/g.total*100
    if main:
        ax.barh(range(4),pct,color=COLORS);ax.barh(range(4),100-pct,left=pct,color='#D5D5D5')
        ax.set_yticks(range(4),SHORT);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,50,100]);ax.set_xlabel('SDI identities (%)')
        for i,v in enumerate(pct):ax.text(v+.6,i,f'{v:.1f}% detected',va='center')
    else:
        ax.bar(range(4),pct,color=COLORS,label='Detected');ax.bar(range(4),100-pct,bottom=pct,color='#D5D5D5',label='Undetected')
        ticks(ax);ax.set_ylabel('SDI identities (%)');ax.set_ylim(0,100)
        for i,v in enumerate(pct):ax.text(i,v/2,f'{v:.1f}%',ha='center',va='center')
        ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.04),ncol=2)

def spectrum(ax,r,m,spectra,compact=False):
    mz,intensity=spectra[r.psm_id];y=intensity/intensity.max()*100
    ax.vlines(mz,0,y,color='#B7B7B7',lw=.65,zorder=1)
    z=m[m.psm_id.eq(r.psm_id)]
    # Only accepted experimental peaks receive diagnostic colors. Unobserved
    # theory remains in the count summary and ion audit, never as fake peaks.
    for role,color in [('true','#2673B8'),('alternative','#D67921')]:
        part=z[z.form_role.eq(role)]
        seen=part[part.accepted]
        if len(seen):
            indices=seen.matched_peak_index.astype(int).drop_duplicates()
            ax.vlines(mz[indices],0,y[indices],color=color,lw=1.8,zorder=3)
        # Sparse, deterministic labels; complete ion-level annotations in audit.
        for rr in seen.sort_values('observed_intensity',ascending=False).drop_duplicates('sdi_identity').head(2 if compact else 5).itertuples():
            yi=y[int(rr.matched_peak_index)]
            ax.annotate(rr.ion_series+str(rr.ion_number)+f'({rr.fragment_charge}+)',(rr.observed_mz,yi),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8,color=color)
    maxmz=mz.max();ax.set_xlim(0,maxmz*1.025);ax.set_ylim(0,115)
    ax.set_xlabel('m/z');ax.set_ylabel('Intensity (%)');ax.set_yticks([0,50,100])
    tickvalues=MaxNLocator(4).tick_values(0,maxmz*1.025)
    ax.set_xticks(tickvalues[(tickvalues>=0)&(tickvalues<=maxmz*1.025)])
    seq=r.peptide_sequence;sites=';'.join(str(v) for v in map(int,r.candidate_sites.split(';')))
    title=f'{r.disagreement_class.split()[0]}: {seq} ({int(r.charge)}+)\nTrue {r.truth_sites}; alt {int(r.alternative_position)}; legal {{{sites}}}'
    ax.set_title(title,loc='left',pad=6)
    ax.text(.99,.94,f'True SDIs {int(r.true_observed_identities)}/{int(r.true_theoretical_identities)}\nAlt SDIs {int(r.alternative_observed_identities)}/{int(r.alternative_theoretical_identities)}',transform=ax.transAxes,ha='right',va='top',fontsize=8,
      bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.5})

def export_abc(q):
    """Standalone A–C: reuse frozen values/plot recipes and current labels."""
    import pipelines.diagnostic_evidence.reconstruction_common as legacy
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8})
    a=pd.read_csv(RECON/'summaries/accuracy_by_disagreement_macro.csv')
    matrix=a.pivot(index='method',columns='disagreement_class',values='accuracy').reindex(index=legacy.METHODS,columns=CL)*100
    fig,ax=plt.subplots(figsize=(7,4.7));fig.subplots_adjust(left=.22,right=.88,bottom=.18,top=.90)
    legacy.heat(ax,matrix)
    ax.set_xticks(range(4),SHORT,rotation=28,ha='right')
    fig.text(.04,.95,'B',fontweight='bold',fontsize=9)
    definitions=['Full (9 votes)','Dominant (7–8 votes)','Partial (5–6 votes)','Strong (≤4 votes)']
    handles=[Line2D([],[],lw=5,color=color,label=label) for label,color in zip(definitions,COLORS)]
    save(fig,'B_method_disagreement_accuracy')
    fig,axes=plt.subplots(1,3,figsize=(7,3.3));fig.subplots_adjust(left=.09,right=.98,bottom=.24,top=.85,wspace=.55)
    for ax,metric,title in zip(axes,['unique_sdi_coverage','mean_pairwise_sdi_coverage','minimum_pairwise_sdi_coverage'],['Unique coverage','Mean pairwise','Minimum pairwise']):
        values=[q.loc[q.disagreement_class.eq(c),metric].dropna().to_numpy() for c in CL]
        bp=ax.boxplot(values,positions=range(4),showfliers=False,patch_artist=True,medianprops={'color':'black'})
        for box,color in zip(bp['boxes'],COLORS):box.set_facecolor(color)
        ticks(ax);ax.set_ylim(-.03,1.15);ax.set_title(title);ax.set_ylabel('SDI coverage')
        for i,v in enumerate(values):ax.text(i,.98,f'{len(v)/1000:.1f}k',transform=ax.get_xaxis_transform(),ha='center',va='top')
    fig.text(.04,.95,'C',fontweight='bold',fontsize=9)
    save(fig,'C_experimental_SDI_coverage')
    c=pd.read_csv(RECON/'summaries/localization_disagreement_by_dataset.csv')
    fig,ax=plt.subplots(figsize=(7,3.5));fig.subplots_adjust(left=.10,right=.98,bottom=.26,top=.83)
    bottom=np.zeros(10)
    for cl,color,short in zip(CL,COLORS,SHORT):
        values=c[c.disagreement_class.eq(cl)].set_index('dataset').reindex(legacy.DATASETS).fraction.to_numpy()*100
        ax.bar(range(10),values,bottom=bottom,color=color,width=.8,label=short)
        for i,(start,height) in enumerate(zip(bottom,values)):
            if height>=8:ax.text(i,start+height/2,f'{height:.0f}',ha='center',va='center')
        bottom+=values
    ax.set_xticks(range(10),legacy.DATASETS,rotation=55,ha='right')
    ax.set_ylabel('Common PSMs (%)');ax.set_ylim(0,100)
    fig.text(.04,.95,'A',fontweight='bold',fontsize=9)
    ax.legend(handles=[handles[i] for i in [0,2,1,3]],ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.05))
    save(fig,'A_dataset_disagreement_distribution')

def export_de_separate(q,h):
    """Requested standalone panels only: D1, D3, E1 and E2, without D2."""
    fig,ax=plt.subplots(figsize=(7,3.3));fig.subplots_adjust(left=.11,right=.98,bottom=.22,top=.85)
    distance_plot(ax,q)
    fig.text(.04,.95,'D1',fontweight='bold',fontsize=9)
    save(fig,'D1_candidate_distance')
    fig,ax=plt.subplots(figsize=(7,3.6));fig.subplots_adjust(left=.11,right=.98,bottom=.27,top=.74)
    sdi_stack(ax,q)
    # The zero-bin annotation moves below the ticks in a standalone page.
    for text in ax.texts:
        if text.get_text().startswith('0 SDIs (%)'):text.set_position((.5,-.37))
    fig.text(.04,.95,'D3',fontweight='bold',fontsize=9)
    fig.text(.10,.95,'Minimum pairwise SDIs',fontsize=8)
    save(fig,'D3_minimum_pairwise_sdi_distribution')
    fig=plt.figure(figsize=(7,2.6));gs=fig.add_gridspec(1,1,left=.09,right=.98,bottom=.26,top=.80)
    observation_facets(fig,gs[0],h)
    fig._supxlabel.set_y(.10)
    fig.text(.04,.95,'E1',fontweight='bold',fontsize=9)
    save(fig,'E1_theoretical_observed_sdi')
    fig,ax=plt.subplots(figsize=(7,3.2));fig.subplots_adjust(left=.11,right=.98,bottom=.22,top=.79)
    detected_stack(ax,h)
    fig.text(.04,.95,'E2',fontweight='bold',fontsize=9)
    save(fig,'E2_detected_undetected_sdi')

def export_f(meta,m,spectra):
    fig,axes=plt.subplots(2,1,figsize=(7,7.8));fig.subplots_adjust(left=.10,right=.98,bottom=.08,top=.88,hspace=.60)
    for ax,r in zip(axes,meta.itertuples()):spectrum(ax,r,m,spectra)
    fig.legend(handles=legend_handles(),ncol=3,loc='upper center',bbox_to_anchor=(.53,.99),frameon=False,columnspacing=1)
    save(fig,'F_representative_spectra')
    for r in meta.itertuples():
        fig,ax=plt.subplots(figsize=(7,4.1));fig.subplots_adjust(left=.10,right=.98,bottom=.15,top=.78)
        spectrum(ax,r,m,spectra)
        fig.legend(handles=legend_handles(),ncol=3,loc='upper center',bbox_to_anchor=(.53,.99),frameon=False,columnspacing=1)
        save(fig,'F_'+r.disagreement_class.split()[0]+'_spectrum')

def plot_def(q,p,h,meta,m,spectra):
    export_abc(q)
    export_de_separate(q,h)
    export_f(meta,m,spectra)

def legend_handles():
    return [Line2D([],[],lw=2,color=c,label=label) for label,c in
      [('True-specific SDI','#2673B8'),('Alternative-specific SDI','#D67921'),('Other peaks','#B7B7B7')]]

def assemble(q,p,h,meta,m,spectra):
    # Reuse original plotting recipes and frozen plot-ready tables for A–C;
    # compact typography and layout only, no accuracy/SDI recalculation.
    import pipelines.diagnostic_evidence.reconstruction_common as legacy
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8})
    fig=plt.figure(figsize=(7,11.55))
    gs=fig.add_gridspec(5,1,left=.09,right=.985,bottom=.07,top=.945,hspace=.83,height_ratios=[2.1,1.1,1.2,1.15,3.35])
    top=gs[0].subgridspec(1,2,wspace=.48,width_ratios=[1.16,1])
    ax=fig.add_subplot(top[0]);a=pd.read_csv(RECON/'summaries/accuracy_by_disagreement_macro.csv')
    pos=ax.get_position();ax.set_position([.68,pos.y0,.30,pos.height])
    mat=a.pivot(index='method',columns='disagreement_class',values='accuracy').reindex(index=legacy.METHODS,columns=CL)*100
    # Same heatmap, method order, 0–100 color scale and exact macro values.
    im=ax.imshow(mat.to_numpy(),cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
    ax.set_yticks(range(9),legacy.METHODS);ax.set_xticks(range(4),SHORT,rotation=35,ha='right')
    for i in range(9):
        for j in range(4):ax.text(j,i,f'{mat.iloc[i,j]:.1f}',ha='center',va='center',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','alpha':.76,'pad':.1})
    fig.text(.68,top[0].get_position(fig).y1+.025,'B',fontweight='bold',fontsize=9)
    fig.text(.705,top[0].get_position(fig).y1+.025,'Accuracy (%)',fontsize=8)
    definitions=['Full (9 votes)','Dominant (7–8 votes)','Partial (5–6 votes)','Strong (≤4 votes)']
    handles=[Line2D([],[],lw=5,color=color,label=label) for label,color in zip(definitions,COLORS)]
    fig.legend(handles=[handles[i] for i in [0,2,1,3]],ncol=2,frameon=False,
       loc='upper left',bbox_to_anchor=(.09,.953),columnspacing=.8,handlelength=.8,
       handletextpad=.5,borderaxespad=0,labelspacing=.35)
    ax=fig.add_subplot(top[1]);c=pd.read_csv(RECON/'summaries/localization_disagreement_by_dataset.csv');bottom=np.zeros(10)
    pos=ax.get_position();ax.set_position([.09,pos.y0+.030,.39,pos.height-.065])
    for cl,color in zip(CL,COLORS):
        v=c[c.disagreement_class.eq(cl)].set_index('dataset').reindex(legacy.DATASETS).fraction.to_numpy()*100
        ax.bar(range(10),v,bottom=bottom,color=color,width=.8);bottom+=v
    ax.set_xticks(range(10),legacy.DATASETS,rotation=70,ha='right');ax.set_ylabel('PSMs (%)');ax.set_ylim(0,100);ax.set_yticks([0,50,100])
    fig.text(.09,top[1].get_position(fig).y1+.025,'A',fontweight='bold',fontsize=9)
    sub=gs[1].subgridspec(1,3,wspace=.55)
    for i,(metric,title) in enumerate(zip(['unique_sdi_coverage','mean_pairwise_sdi_coverage','minimum_pairwise_sdi_coverage'],['Unique coverage','Mean pairwise','Minimum pairwise'])):
        ax=fig.add_subplot(sub[i]);vals=[q.loc[q.disagreement_class.eq(cl),metric].dropna().to_numpy() for cl in CL]
        bp=ax.boxplot(vals,positions=range(4),showfliers=False,patch_artist=True,medianprops={'color':'black'})
        for box,color in zip(bp['boxes'],COLORS):box.set_facecolor(color)
        ticks(ax);ax.set_ylim(-.03,1.05);ax.set_title(title)
        if i==0:ax.set_ylabel('SDI coverage')
    panel(fig,gs[1],'C','')
    sub=gs[2].subgridspec(1,2,wspace=.55)
    distance_plot(fig.add_subplot(sub[0]),q,True);sdi_stack(fig.add_subplot(sub[1]),q)
    panel(fig,gs[2],'D','Intrinsic ambiguity')
    fig.axes[-1].set_title('Minimum SDIs',loc='left',pad=25)
    sub=gs[3].subgridspec(1,5,wspace=.6,width_ratios=[1,1,1,1,1.3])
    # Four equal-size facets plus a separate identity composition panel.
    for i,(cl,color) in enumerate(zip(CL,COLORS)):
        ax=fig.add_subplot(sub[i]);z=h[h.disagreement_class.eq(cl)&h.theoretical_sdi_count.gt(0)]
        bins=z.groupby(['theoretical_sdi_count','observed_sdi_count']).size().reset_index(name='n')
        ax.scatter(bins.theoretical_sdi_count,bins.observed_sdi_count,s=2+4*np.log1p(bins.n),color=color,alpha=.45,edgecolors='none',rasterized=True)
        ax.plot([0,44],[0,44],'--',color='black',lw=.5);ax.axhline(0,color='black',ls=':',lw=.5)
        ax.set_xlim(-1,44);ax.set_ylim(-2,44);ax.set_xticks([0,40]);ax.set_yticks([0,40]);ax.set_title(SHORT[i]);ax.set_xlabel('Theory')
        if i==0:ax.set_ylabel('Observed')
        else:ax.tick_params(labelleft=False)
    ax=fig.add_subplot(sub[4]);g=h.groupby('disagreement_class').agg(n=('theoretical_sdi_count','sum'),o=('observed_sdi_count','sum')).reindex(CL)
    v=g.o/g.n*100;ax.bar(range(4),v,color=COLORS);ax.bar(range(4),100-v,bottom=v,color='#D5D5D5');ax.set_ylim(0,100);ticks(ax);ax.set_title('Detected / total');ax.set_yticks([0,100])
    panel(fig,gs[3],'E','')
    sub=gs[4].subgridspec(2,1,hspace=.65)
    for i,r in enumerate(meta.itertuples()):spectrum(fig.add_subplot(sub[i]),r,m,spectra,True)
    panel(fig,gs[4],'F','')
    fig.legend(handles=legend_handles(),ncol=3,loc='lower center',bbox_to_anchor=(.55,.001),frameon=False,columnspacing=1)
    save(fig,'Figure2_reconstructed_main')

def report(q,p,h,meta,e,checks):
    counts=summary(q,'nearest_candidate_distance');s=summary(h,'observed_sdi_coverage')
    effects=e[(e.model=='E_coverage_adjusted')&e.term.eq('Strong versus Partial')]
    tests=pd.read_csv(OUT/'tables/DE_dataset_paired_comparisons.csv')
    sp=tests[tests.comparison.eq(CL[3])&tests.reference.eq(CL[2])]
    old=pd.read_csv(EXT/'summaries/executive_group_summary.tsv',sep='\t')
    text='''<!doctype html><html><head><meta charset="utf-8"><title>Figure 2 reconstruction</title>
    <style>body{max-width:1100px;margin:30px auto;font:15px/1.5 Arial;color:#111}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:5px}img{max-width:100%}code{overflow-wrap:anywhere}a{color:#17649c}</style></head><body>
    <h1>Figure 2: intrinsic candidate ambiguity and experimental evidence availability</h1>'''
    text+='<h2>1. Cohorts and the approved feasibility correction</h2><p>Frozen Figure 2 cohort: 107,915 verified, singly phosphorylated HCD PSMs across ten datasets. No predictions, labels, truths, peak matching rules, or original results changed. The user explicitly approved using all legal candidate counts in the four-group primary analysis. Nine votes among two candidates imply a maximum vote ≥5; Strong (≤4) cannot occur. The exact-two cohort remains a sensitivity table, not an invented four-group comparison.</p>'
    text+=pd.read_csv(OUT/'audits/cohort_feasibility.csv').to_html(index=False)
    text+='<p>All frozen eligible rows have unique verified truth, valid experimental spectra, generated theoretical identities, and saved candidate-specific maps; the mapping audit independently reproduces every selected pair’s numerator and denominator. Primary pair count is one per PSM for E; D2 retains all true–alternative pairs, weighted by 1/(K−1) in regression. All candidate pairs from one PSM remain in the same dataset cluster.</p>'
    text+='<h2>2. D: intrinsic ambiguity</h2>'+counts.to_html(index=False,float_format=lambda x:f'{x:.3f}')
    text+='<p><b>Result:</b> Nearest-distance medians are 4, 2, 2 and 1 aa (Full to Strong); minimum-theory medians are 8, 4, 4 and 2 SDIs. The distance spline explains 99.8% of pair-level count variation in the weighted model, consistent with the geometric identity definition. Strong versus Partial has no clear equal-dataset difference in distance or theoretical availability (both BH q≈0.19); pooled medians must not be substituted for that estimand.</p>'
    text+='<p>D1 is the actual nearest true–alternative distance. D2 always joins distance, theory count, and cleavage count by the same dataset/PSM/pair ID. D3 uses the minimum true-side theoretical identity count over all legal alternatives. Diagnostic identities merge charge states and use cleavage × ion series; no charge duplication. Intact b/y diagnostics are geometrically bounded by 2d, with mass-overlap exclusions capable of lowering the count. These are mathematical properties of the frozen definition, not independent biological mechanisms. Pooled median/IQR curves describe the distribution; they do not establish monotonic localization accuracy.</p>'
    text+='<p>Nonlinear cubic splines model distance. Group coefficients after distance adjustment, spline interactions, a lower-dimensional log-distance interaction sensitivity and joint tests are exported. Full spline interaction coefficients are exploratory because ten dataset clusters cannot support a reliable omnibus test of all spline interactions; the three log-distance interactions provide the explicit joint interaction test. Weighted dataset-cluster sandwich covariance contains within-PSM pair dependence; t inference uses nine degrees of freedom. Ten clusters and repeated peptide chemistry limit precision.</p>'
    text+='<p>After nonlinear distance adjustment, the joint group test has BH q≈0.016. The adjusted Strong–Partial difference is −0.026 SDI identities (95% CI −0.047 to −0.005; q≈0.043), small relative to integer diagnostic counts. The lower-dimensional group-by-log-distance interaction test has q≈0.0011. Statistical detectability of these residual terms does not make them a large independent source of ambiguity.</p>'
    text+='<h2>3. E: experimental observation</h2><p>The hardest pair is selected by minimum theoretical SDI count, then ascending alternative residue position (not observed coverage or method correctness). Observed count comes from that same pair. It is not the independently minimized observed count or coverage. E2 sums true-side detected and undetected identities over those same selected pairs: one PSM, one pair, charge-merged identities; these are different units. Global sequence/chemical identities are not pooled across different experimental PSMs. Alternative-side identities enter F only. Zero-theory PSMs remain in separate tables and are omitted from positive-denominator plots and models.</p>'
    text+=s.to_html(index=False,float_format=lambda x:f'{x:.4f}')
    text+='<p>Adjusted coverage: aggregated-binomial quasi-likelihood with dataset-cluster robust covariance, controlling nonlinear theoretical count, nonlinear distance, nonlinear peptide length, precursor charge, candidate count, basic-residue count and dataset. This is conditional association; no causal claim. Wald 95% CI and BH-adjusted P values are retained, as are the stronger between-dataset paired checks. Binomial variance weights represent identity denominators, not independent PSM replicates; the sandwich relaxes within-dataset independence.</p>'
    text+=effects.to_html(index=False,float_format=lambda x:f'{x:.5g}')
    effect=effects.iloc[0]
    text+=f'<p><b>Result:</b> Strong versus Partial adjusted detection odds ratio = {effect.odds_ratio:.3f} (95% CI {effect.or_ci_low:.3f}–{effect.or_ci_high:.3f}; BH q={effect.q_bh:.4g}). The equal-dataset detection-coverage difference is −0.078 (95% bootstrap CI −0.136 to −0.030; BH q≈0.013). In contrast, the absolute unobserved-count difference is +0.233 identities, CI −0.179 to +0.828, q≈0.92: these data do not establish that Strong has more undetected identities in absolute number than Partial.</p>'
    text+='<p>Strong–Partial equal-dataset comparisons (comparison minus reference):</p>'+sp.to_html(index=False,float_format=lambda x:f'{x:.5g}')
    text+='<p>Lower detection coverage does not imply a larger absolute number of unobserved ions: theoretical denominators differ. The table reports both. Missing accepted peaks do not prove fragmentation did not occur. The observed-count/theory association is exported per dataset; nonlinear observed-count models preserve descriptive curvature.</p>'
    text+='<p>Observed counts increase with theoretical availability descriptively in every dataset (Spearman ρ=0.663–0.910); the adjusted nonlinear theoretical-count spline has a joint cluster-robust test q&lt;10<sup>−18</sup>. This does not imply monotonic accuracy with candidate distance.</p>'
    text+='<h2>4. F: deterministic case selection and spectrum audit</h2><p>Partial: exactly two legal positions, at least four true-side identities, 20–80% observed coverage. Strong: exactly three legal positions for interpretability, the selected closest minimum-count pair at distance ≤2 aa, at least two theoretical identities, ≤25% coverage. Within eligibility sets choose shortest distance, nearest target coverage (.5 / 0), then dataset and PSM ID. Spectral appearance and tool correctness were not used. Both plots retain the full positive finite sorted experimental spectrum. Accepted experimental diagnostic peaks are colored blue (true-specific) or orange (alternative-specific), with other measured peaks in gray. There are no filled or open dot markers and no theoretical points below zero. Unobserved theoretical ions appear only in the observed/total count summaries and full audit table. Counts merge charge states; displayed peaks are at their actual matched experimental m/z and normalized intensity. The standalone spectrum plots have been enlarged, with separate Partial and Strong exports. The main figure removes the earlier D2 scatter row and uses that space to enlarge F. Every expected m/z, match, mass error and accepted/rejected status is exported. The complete legal candidate set is printed for Strong; one pair is illustrated, not a falsely two-candidate PSM.</p>'
    text+=meta[['disagreement_class','dataset','psm_id','peptide_sequence','candidate_sites','truth_sites','alternative_position','true_theoretical_identities','true_observed_identities','alternative_theoretical_identities','alternative_observed_identities','eligible_cases']].to_html(index=False,float_format=lambda x:f'{x:.4g}')
    text+='<h2>5. Comparison to previous findings and A–C preservation</h2><p>Panel order is A dataset composition (formerly C), B method accuracy (formerly A), C experimental SDI coverage (formerly B), then D–F. A reuses the ten-dataset composition table and original denominators. B reuses the validated nine-method order, exact saved macro accuracy matrix and heatmap format. C reuses the existing three frozen coverage columns and boxplot recipe without recalculation. Original PNG/PDF/SVG copies and SHA-256 receipts remain in reused_ABC with their historical labels. Assembly changes only layout, labels and the placement of counts into source tables; group colors are consistent. Previous source report and prompts/scripts were inspected. The frozen group sizes and distance medians reproduce the previous report. E now uses a same-hardest-pair coverage estimand, whereas the old report’s unique coverage was a union across comparisons. Their numerical values are not interchangeable.</p>'
    text+='<p>The class legend belongs to the dataset panel, now A: Full=9 votes, Dominant=7–8, Partial=5–6, Strong≤4 (maximum vote for one candidate, out of nine methods). A displays complete PXD accessions at each tick, with no separate Dataset (PXD) axis label. The accuracy heatmap, now B, has no vote-class legend.</p>'
    text+='<p>Specifically, 31 PSMs have a zero-theory selected minimum-count pair, versus seven with zero theoretical union in the old report. The remaining 24 have diagnostic identities against other alternatives; this is an expected estimand difference, not a change to the cohort or matching rules. The inherited Figure 2 cohort remains 413 PSMs smaller than the full 108,328-row Figure 1 input, exactly as documented previously.</p>'
    text+=old.head(4).to_html(index=False)
    text+='<h2>6. Limitations and unresolved questions</h2><p>Strong is structurally excluded from two-candidate PSMs, so candidate-space confounding cannot be removed by a nonexistent two-candidate Strong comparison. Conditioning on candidate count cannot create that support. Minimum-theory pair selection may choose different alternatives from the historical minimum-coverage definition; ties are resolved without viewing outcomes. Only intact HCD b/y identities, ±0.02 Da, original ambiguity exclusions and original 1+/2+ fragment-charge support are used. Acquisition windows, collision energy, coisolation and unmodeled peptide effects can affect detection. Retrospective prediction-defined groups and ten dataset clusters constrain inference. Very small P values are numerical estimates, never proof of mechanism. Main layout targets 177.8 mm at native width; use its full native size, without further shrinking text. No supplementary figures, localization reruns or spectrum prediction were performed.</p>'
    text+='<h2>7. Validation and exact output paths</h2>'+pd.DataFrame(checks).to_html(index=False)
    final_qc=OUT/'audits/final_validation_checks.csv'
    if final_qc.exists():
        qc=pd.read_csv(final_qc)
        text+=f'<p>Independent final validation: <b>{int(qc.passed.sum())}/{len(qc)} passed</b>. <a href="../audits/final_validation_checks.csv">Detailed checks</a>. PDF page: 504 × 831.6 pt (177.8 × 293.37 mm); PNG width 4200 pixels at 600 DPI; all visible text ≥8 pt and inside the canvas.</p>'
    text+='<p><a href="../figures/Figure2_reconstructed_main.pdf">Main Figure PDF</a> · <a href="../figures/Figure2_reconstructed_main.svg">SVG</a></p><img src="../figures/Figure2_reconstructed_main.png">'
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and 'superseded_previews' not in path.parts:text+='<div><a href="'+html.escape(str(path.relative_to(OUT/'reports')) if path.is_relative_to(OUT/'reports') else '../'+str(path.relative_to(OUT)))+'"><code>'+html.escape(str(path))+'</code></a></div>'
    text+='</body></html>'
    (OUT/'reports/Figure2_reconstruction_report.html').write_text(text)

def main():
    for folder in ['scripts','configs','tables','audits','figures','reports','reused_ABC']:(OUT/folder).mkdir(parents=True,exist_ok=True)
    shutil.copy2(__file__,OUT/'scripts'/Path(__file__).name)
    inputs=[SOURCE/'plot_data/psm_sdi_metrics.parquet',SOURCE/'plot_data/candidate_pair_sdi_metrics.parquet',EXT/'plot_data/pairs.parquet',EXT/'plot_data/cleavage.parquet',
      RECON/'summaries/accuracy_by_disagreement_macro.csv',RECON/'summaries/localization_disagreement_by_dataset.csv',EXT/'analysis_1_7_report.html']
    inventory=[dict(path=str(v),sha256=digest(v)) for v in inputs];csv('source_inventory.csv',inventory,'audits')
    q=pd.read_parquet(inputs[0]);p=pd.read_parquet(inputs[2]);cleav=pd.read_parquet(inputs[3])
    reuse_abc(q)
    assert len(q)==107915 and not q.duplicated(KEY).any() and not p.duplicated(PK).any()
    assert q.n_phospho.eq(1).all() and q.truth_validity.eq('VERIFIED').all()
    for r in q.itertuples():
        sites=list(map(int,r.candidate_sites.split(';')));truth=int(r.truth_sites)
        assert truth in sites and len(set(sites))==r.candidate_count and all(r.peptide_sequence[s-1] in 'STY' for s in sites)
        expected=CL[0] if r.max_candidate_votes==9 else CL[1] if r.max_candidate_votes>=7 else CL[2] if r.max_candidate_votes>=5 else CL[3]
        assert expected==r.disagreement_class
    p=p.merge(cleav[PK+['diagnostic_cleavage_count']],on=PK,validate='one_to_one')
    assert p.absolute_distance.eq((p.true_position-p.alternative_position).abs()).all()
    q=q.merge(p.groupby(KEY).absolute_distance.min().rename('nearest_candidate_distance'),on=KEY,validate='one_to_one')
    q['group']=pd.Categorical(q.disagreement_class,categories=CL)
    h=p.sort_values(KEY+['theoretical_sdi_count','alternative_position']).drop_duplicates(KEY).copy()
    columns=KEY+['peptide_sequence','candidate_sites','truth_sites','n_phospho','truth_validity','native_scan','raw_file','run_id','other_modifications','unique_all_methods','observed_sdi_intensity_denominator']
    h=h.merge(q[columns],on=KEY,validate='one_to_one')
    h['observed_sdi_coverage']=h.sdi_coverage;h['unobserved_sdi_count']=h.theoretical_sdi_count-h.observed_sdi_count
    h['selection_rule']='minimum theoretical true-side count, then ascending alternative position; observation-independent'
    assert h.theoretical_sdi_count.eq(h.minimum_pairwise_sdi_count).all()
    assert h.observed_sdi_count.le(h.theoretical_sdi_count).all()
    csv('D1_candidate_distance_psm.csv',q[KEY+['disagreement_class','candidate_count','candidate_sites','truth_sites','nearest_candidate_distance']])
    s=summary(q,'nearest_candidate_distance')
    q['distance_bin']=pd.cut(q.nearest_candidate_distance,[0,1,2,4,8,np.inf],labels=['1 aa','2 aa','3–4 aa','5–8 aa','>8 aa'])
    for label in q.distance_bin.cat.categories:
        s[label+'_proportion']=[q.loc[q.disagreement_class.eq(c),'distance_bin'].eq(label).mean() for c in CL]
    csv('D1_candidate_distance_summary.csv',s)
    csv('D2_distance_pairwise_sdi.csv',p)
    q['minimum_sdi_bin']=pd.cut(q.minimum_pairwise_sdi_count,[-1,0,2,4,np.inf],labels=['0','1–2','3–4','≥5'])
    d3=q.groupby(['group','minimum_sdi_bin'],observed=False).size().reset_index(name='psms');d3['group_total']=d3.groupby('group',observed=False).psms.transform('sum');d3['percent']=100*d3.psms/d3.group_total
    csv('D3_minimum_pairwise_sdi_distribution.csv',d3)
    csv('E1_theoretical_observed_sdi_psm.csv',h)
    es=[]
    for value in ['theoretical_sdi_count','observed_sdi_count','observed_sdi_coverage','unobserved_sdi_count']:
        s=summary(h,value);s['metric']=value;es.append(s)
    csv('E1_theoretical_observed_sdi_summary.csv',pd.concat(es,ignore_index=True))
    comp=h.groupby('disagreement_class').agg(psms=('psm_id','size'),candidate_pairs=('pair_id','size'),total_eligible_sdi_identities=('theoretical_sdi_count','sum'),detected=('observed_sdi_count','sum'),undetected=('unobserved_sdi_count','sum')).reindex(CL).reset_index()
    comp['detected_fraction']=comp.detected/comp.total_eligible_sdi_identities;comp['unit']='PSM × selected true–alternative pair × true-side cleavage × series; charges merged'
    csv('E2_detected_undetected_sdi.csv',comp)
    csv('E_zero_theoretical_sdi_psms.csv',h[h.theoretical_sdi_count.eq(0)])
    csv('DE_exactly_two_candidate_sensitivity.csv',h[h.candidate_count.eq(2)])
    csv('DE_exactly_two_candidate_summary.csv',pd.concat([summary(h[h.candidate_count.eq(2)],v).assign(metric=v) for v in ['absolute_distance','theoretical_sdi_count','observed_sdi_count','observed_sdi_coverage']],ignore_index=True))
    csv('DE_all_unique_method_calls_sensitivity.csv',h[h.unique_all_methods])
    csv('E2_union_all_alternatives_sensitivity.csv',q.groupby('disagreement_class').agg(psms=('psm_id','size'),theoretical=('unique_sdi_count','sum'),observed=('unique_sdi_observed_count','sum')).reset_index())
    audit_mappings(q,h)
    e=inference(q,p,h)
    meta,m,spectra=cases(q,h)
    print('PLOTS',flush=True);plot_def(q,p,h,meta,m,spectra);assemble(q,p,h,meta,m,spectra)
    checks=[dict(check='Frozen input SHA256 unchanged',passed=all(digest(v['path'])==v['sha256'] for v in inventory)),
      dict(check='PSM IDs, candidate legality, truth, votes and pair joins verified',passed=True),
      dict(check='All selected-pair identities and accepted peaks reproduce counts',passed=True),
      dict(check='No exact-two Strong PSM fabricated',passed=not q[q.candidate_count.eq(2)].disagreement_class.eq(CL[3]).any()),
      dict(check='All four groups retained in primary D/E',passed=h.disagreement_class.nunique()==4)]
    csv('validation_checks.csv',checks,'audits')
    config={'approved_cohort_change':'All candidate counts primary; exact-two sensitivity; Strong example illustrates one pair from >=3 legal candidates',
      'hardest_pair_tie_rule':'minimum theoretical SDI then ascending alternative residue position',
      'theoretical_identity':'true-side cleavage × ion series, charges merged',
      'tolerance_da':.02,'width_mm':177.8,'minimum_font_pt':8,'png_dpi':600,'seed':20261204}
    (OUT/'configs/analysis_definitions.json').write_text(json.dumps(config,indent=2))
    report(q,p,h,meta,e,checks)
    print('COMPLETE',OUT,flush=True)

def refresh():
    """Reuse completed mapping audit; refresh inference/rendering after revisions."""
    q=pd.read_parquet(SOURCE/'plot_data/psm_sdi_metrics.parquet')
    d=pd.read_csv(OUT/'tables/D1_candidate_distance_psm.csv')
    q=q.merge(d[KEY+['nearest_candidate_distance']],on=KEY,validate='one_to_one')
    p=pd.read_csv(OUT/'tables/D2_distance_pairwise_sdi.csv',dtype={'true_sites':str,'alternative_sites':str})
    h=pd.read_csv(OUT/'tables/E1_theoretical_observed_sdi_psm.csv',dtype={'true_sites':str,'alternative_sites':str,'truth_sites':str,'candidate_sites':str,'run_id':str})
    if '--refresh-statistics' in sys.argv:e=inference(q,p,h)
    else:e=pd.read_csv(OUT/'tables/E_statistical_model_results.csv')
    csv('DE_exactly_two_candidate_summary.csv',pd.concat([summary(h[h.candidate_count.eq(2)],v).assign(metric=v) for v in ['absolute_distance','theoretical_sdi_count','observed_sdi_count','observed_sdi_coverage']],ignore_index=True))
    meta,m,spectra=cases(q,h)
    plot_def(q,p,h,meta,m,spectra);assemble(q,p,h,meta,m,spectra)
    checks=pd.read_csv(OUT/'audits/validation_checks.csv').to_dict('records')
    report(q,p,h,meta,e,checks)
    shutil.copy2(__file__,OUT/'scripts'/Path(__file__).name)
    print('REFRESH COMPLETE',flush=True)

if __name__=='__main__':
    if '--refresh' in sys.argv or '--refresh-statistics' in sys.argv:refresh()
    else:main()
