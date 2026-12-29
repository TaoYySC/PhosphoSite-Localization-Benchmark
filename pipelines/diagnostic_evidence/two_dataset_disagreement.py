#!/usr/bin/env python3
"""Rebuild the nine requested Figure 2 panels for the two major datasets.

Frozen nine-method calls define the same four vote classes. SDI identities,
accepted spectrum matches, and candidate geometry retain their audited definitions.
All filtering precedes summaries; each dataset is displayed independently.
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
from collections import Counter
import argparse
import hashlib
import html
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "localization_benchmark"))
import pipelines.localization_benchmark.ten_dataset_accuracy as base
import pipelines.diagnostic_evidence.intrinsic_experimental as intrinsic

ROOT=base.ROOT
B=ROOT/'results/manuscript_figures/main/Figure2_SpectralEvidence'
OUT=B/'two_dataset_v1'
DATASETS=('PXD000138','PXD031171')
CL=intrinsic.CL
SHORT=intrinsic.SHORT
COLORS=intrinsic.COLORS
KEY=['dataset','psm_id']
FIGURES=[]
SOURCES=[]


def load(path):
    SOURCES.append(dict(path=str(path),sha256=base.digest(path)))
    f=pd.read_parquet(path,filters=[('dataset','in',list(DATASETS))]) if path.suffix=='.parquet' else pd.read_csv(path,low_memory=False)
    return f[f.dataset.isin(DATASETS)].copy()


def table(name,f):
    assert set(f.dataset.unique())<=set(DATASETS) if 'dataset' in f else True
    f.to_csv(OUT/'tables'/name,index=False,na_rep='NA')


def save(fig,name,caption):
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_text():
            text.set_fontsize(max(13,text.get_fontsize()))
            text.set_fontweight('normal')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    outside=[]
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text().strip():continue
        box=text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1:
            outside.append(text.get_text())
    # Constrained layout can take a second draw to settle shared labels.
    assert not outside,(name,outside)
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)
    meta=dict(figure=name,datasets=list(DATASETS),caption=caption,text_outside_canvas=outside)
    (OUT/'configs'/f'{name}_caption.json').write_text(json.dumps(meta,indent=2)+'\n')
    FIGURES.append(meta)
    print('SAVED',name,flush=True)


def box(ax,q,metric,label):
    values=[q.loc[q.disagreement_class.eq(c),metric].dropna().to_numpy() for c in CL]
    bp=ax.boxplot(values,positions=range(4),showfliers=False,patch_artist=True,
                  widths=.55,medianprops={'color':'black','linewidth':1.5})
    for patch,color in zip(bp['boxes'],COLORS):patch.set_facecolor(color)
    ax.set_xticks(range(4),SHORT,rotation=30,ha='right')
    ax.set_ylabel(label)
    return values


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.output.resolve()
    for folder in ['figures','tables','plot_data','audits','configs','reports','scripts']:
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':14,'axes.labelsize':14,'axes.titlesize':18,
        'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':14,
        'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    q=load(intrinsic.SOURCE/'plot_data/psm_sdi_metrics.parquet')
    h=load(intrinsic.OUT/'tables/E1_theoretical_observed_sdi_psm.csv')
    h['run_id']=h.run_id.astype(str)
    geometry=load(intrinsic.EXT/'plot_data/psm_ambiguity_features.parquet')
    distances=load(intrinsic.OUT/'tables/D1_candidate_distance_psm.csv')
    q=q.merge(distances[KEY+['nearest_candidate_distance']],on=KEY,validate='one_to_one')
    long=load(base.OUT/'plot_data/psm_evaluation.parquet')
    valid=long[long.common_evaluable&long.method_evaluable].copy()
    pred=valid.pivot(index=KEY,columns='method',values='predicted_sites').reindex(columns=base.METHODS)
    assert pred.notna().all().all()
    votes=pred.apply(lambda r:max(Counter(r).values()),axis=1).rename('recomputed_votes').reset_index()
    check=q.merge(votes,on=KEY,validate='one_to_one')
    assert check.recomputed_votes.eq(check.max_candidate_votes).all()
    expected=np.select([check.recomputed_votes.eq(9),check.recomputed_votes.ge(7),check.recomputed_votes.ge(5)],CL[:3],default=CL[3])
    assert (expected==check.disagreement_class).all()
    assert not q.duplicated(KEY).any() and not h.duplicated(KEY).any()
    assert set(map(tuple,h[KEY].to_numpy()))==set(map(tuple,q[KEY].to_numpy()))
    assert set(map(tuple,geometry[KEY].to_numpy()))==set(map(tuple,q[KEY].to_numpy()))
    assert q.groupby('dataset').size().reindex(DATASETS).tolist()==[66945,31928]
    assert h.observed_sdi_count.le(h.theoretical_sdi_count).all()
    np.testing.assert_array_equal(h.theoretical_sdi_count,h.minimum_pairwise_sdi_count)
    for name,f in [('psm_sdi_metrics',q),('selected_minimum_count_pairs',h),('psm_geometry',geometry)]:
        f.to_parquet(OUT/'plot_data'/f'{name}.parquet',index=False)
    selected=q[q.disagreement_class.isin(CL[2:])]
    selected[KEY+['disagreement_class','max_candidate_votes']].to_csv(OUT/'tables/partial_strong_cohort.csv',index=False)
    counts=q.groupby(['dataset','disagreement_class']).size().rename('psms').reset_index()
    counts['common_psms']=counts.dataset.map(q.groupby('dataset').size())
    counts['fraction']=counts.psms/counts.common_psms
    table('localization_disagreement_by_dataset.csv',counts)
    acc=valid.merge(q[KEY+['disagreement_class']],on=KEY,validate='many_to_one')
    acc=acc.groupby(['dataset','method','disagreement_class']).agg(psms=('psm_id','size'),correct=('is_correct','sum')).reset_index()
    acc['accuracy']=acc.correct/acc.psms
    table('accuracy_across_disagreement_levels.csv',acc)
    # Reproduce the audited accuracy inputs independently from frozen predictions.
    old=load(intrinsic.RECON/'summaries/accuracy_by_disagreement.csv')
    compare=acc.merge(old,on=['dataset','method','disagreement_class'],suffixes=('','_old'),validate='one_to_one')
    assert len(compare)==2*9*4
    np.testing.assert_array_equal(compare.correct,compare.correct_old)
    np.testing.assert_array_equal(compare.psms,compare.psms_old)

    fig,ax=plt.subplots(figsize=(9,6.5),layout='constrained');bottom=np.zeros(2)
    for cl,color in zip(CL,COLORS):
        values=counts[counts.disagreement_class.eq(cl)].set_index('dataset').fraction.reindex(DATASETS).to_numpy()*100
        ax.bar(DATASETS,values,bottom=bottom,color=color,width=.55,label=cl,edgecolor='white')
        for i,(start,height) in enumerate(zip(bottom,values)):
            if height>=3:ax.text(i,start+height/2,f'{height:.1f}',ha='center',va='center')
        bottom+=values
    ax.set_ylim(0,100);ax.set_ylabel('Common evaluable PSMs (%)')
    ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=10)
    save(fig,'A_dataset_disagreement_distribution','Nine-method largest complete-isoform votes: Full=9, Dominant=7–8, Partial=5–6, Strong≤4. Independent common-cohort denominators per dataset; deterministic frozen top-1 tie calls retained.')

    fig,axes=plt.subplots(1,2,figsize=(17,7),layout='constrained')
    for ax,ds in zip(axes,DATASETS):
        matrix=acc[acc.dataset.eq(ds)].pivot(index='method',columns='disagreement_class',values='accuracy').reindex(index=base.METHODS,columns=CL)*100
        im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=100,aspect='auto')
        ax.set_xticks(range(4),SHORT,rotation=30,ha='right');ax.set_yticks(range(9),base.METHODS);ax.set_title(ds)
        for i in range(9):
            for j in range(4):
                value=matrix.iloc[i,j];ax.text(j,i,f'{value:.1f}',ha='center',va='center',color='white' if value>70 else 'black')
    fig.colorbar(im,ax=axes,label='Localization accuracy (%)',shrink=.85)
    save(fig,'B_method_disagreement_accuracy','Exact per-dataset correctness in the same nine-method common cohort and vote classes; no ten-dataset macro averaging.')

    metrics=['unique_sdi_coverage','mean_pairwise_sdi_coverage','minimum_pairwise_sdi_coverage']
    labels=['Unique SDI coverage','Mean pairwise SDI coverage','Minimum pairwise SDI coverage']
    fig,axes=plt.subplots(2,3,figsize=(18,11),layout='constrained')
    for row,ds in enumerate(DATASETS):
        for ax,metric,label in zip(axes[row],metrics,labels):
            values=box(ax,q[q.dataset.eq(ds)],metric,label);ax.set_ylim(-.03,1.16);ax.set_title(ds)
            for i,v in enumerate(values):ax.text(i,1.08,f'n={len(v):,}',ha='center',fontsize=9)
    save(fig,'C_experimental_SDI_coverage','PSM-level SDI coverage distributions, separately for each dataset. Median/IQR with 1.5 IQR whiskers; outliers hidden. Missing denominators remain missing; counts show nonmissing PSMs.')

    fig,axes=plt.subplots(1,2,figsize=(15,6.5),layout='constrained')
    for ax,ds in zip(axes,DATASETS):
        part=q[q.dataset.eq(ds)]
        intrinsic.distance_plot(ax,part);ax.set_title(ds)
    upper=q.nearest_candidate_distance.max()+1
    for ax in axes:ax.set_ylim(0,upper)
    save(fig,'D1_candidate_distance','Nearest true-to-alternative candidate distance per PSM. Frozen candidate set and truth, separately by dataset/class; violin distributions with median/IQR and 1.5 IQR whiskers.')

    bins=['0','1–2','3–4','≥5']
    q['minimum_sdi_bin']=pd.cut(q.minimum_pairwise_sdi_count,[-1,0,2,4,np.inf],labels=bins)
    d3=q.groupby(['dataset','disagreement_class','minimum_sdi_bin'],observed=False).size().rename('psms').reset_index()
    d3['group_total']=d3.groupby(['dataset','disagreement_class']).psms.transform('sum')
    d3['percent']=d3.psms/d3.group_total*100
    table('D3_minimum_pairwise_sdi_distribution.csv',d3)
    fig,axes=plt.subplots(1,2,figsize=(17,7.5),layout='constrained')
    for ax,ds in zip(axes,DATASETS):
        tab=d3[d3.dataset.eq(ds)].pivot(index='disagreement_class',columns='minimum_sdi_bin',values='percent').reindex(index=CL,columns=bins)
        bottom=np.zeros(4)
        for label,color in zip(bins,['#252525','#8C6BB1','#B3CDE3','#E0ECF4']):
            v=tab[label].to_numpy();ax.bar(range(4),v,bottom=bottom,color=color,label=label,edgecolor='white',linewidth=.5)
            for i,(start,height) in enumerate(zip(bottom,v)):
                if height>=5:ax.text(i,start+height/2,f'{height:.0f}%',ha='center',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=.2))
            bottom+=v
        intrinsic.ticks(ax);ax.set_ylim(0,116);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('PSMs (%)');ax.set_title(ds)
        totals=d3[d3.dataset.eq(ds)].groupby('disagreement_class',observed=True).psms.sum().reindex(CL)
        for i,n in enumerate(totals):ax.text(i,103,f'{n:,}',ha='center',fontsize=10)
        zero=' / '.join(f'{v:.3f}' for v in tab['0'])
        ax.set_xlabel('0 SDIs (%), Full / Dominant / Partial / Strong:\n'+zero,fontsize=10,labelpad=12)
        ax.legend(ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.08),handlelength=.9,columnspacing=.7)
    save(fig,'D3_minimum_pairwise_sdi_distribution','Minimum theoretical true-side SDI count across legal true–alternative pairs, per PSM. Fixed bins 0, 1–2, 3–4, ≥5. Zero-bin percentages explicitly retained; independent dataset/class denominators.')

    fig,axes=plt.subplots(2,4,figsize=(19,10),layout='constrained',sharex=True,sharey=True)
    scatter=[]
    for row,ds in enumerate(DATASETS):
        for ax,cl,short,color in zip(axes[row],CL,SHORT,COLORS):
            z=h[h.dataset.eq(ds)&h.disagreement_class.eq(cl)&h.theoretical_sdi_count.gt(0)]
            cells=z.groupby(['theoretical_sdi_count','observed_sdi_count']).size().reset_index(name='psms')
            table_part=cells.assign(dataset=ds,disagreement_class=cl);scatter.append(table_part)
            ax.scatter(cells.theoretical_sdi_count,cells.observed_sdi_count,s=5+14*np.log1p(cells.psms),color=color,alpha=.4,edgecolors='none',rasterized=True)
            ax.plot([0,44],[0,44],color='black',ls='--',lw=.8);ax.axhline(0,color='black',ls=':',lw=.8)
            ax.set_xlim(-1,44);ax.set_ylim(-2,44);ax.set_xticks([0,20,40]);ax.set_yticks([0,20,40]);ax.set_title(f'{ds}\n{short}')
        axes[row,0].set_ylabel('Observed SDIs')
    fig.supxlabel('Theoretical SDIs in the selected minimum-count pair')
    table('E1_theoretical_observed_scatter_counts.csv',pd.concat(scatter,ignore_index=True))
    save(fig,'E1_theoretical_observed_sdi','One pair per PSM: minimum theoretical true-side SDI count, tie broken by ascending alternative position independently of observed peaks. Zero-theory pairs excluded from scatter and saved separately. Bubble area increases with log coordinate-cell PSM count; identical limits throughout.')

    e2=h.groupby(['dataset','disagreement_class']).agg(psms=('psm_id','size'),theoretical=('theoretical_sdi_count','sum'),detected=('observed_sdi_count','sum')).reset_index()
    e2['undetected']=e2.theoretical-e2.detected;e2['detected_fraction']=e2.detected/e2.theoretical
    table('E2_detected_undetected_sdi.csv',e2);table('E_zero_theoretical_sdi_psms.csv',h[h.theoretical_sdi_count.eq(0)])
    fig,axes=plt.subplots(1,2,figsize=(15,6.5),layout='constrained')
    for ax,ds in zip(axes,DATASETS):
        intrinsic.detected_stack(ax,h[h.dataset.eq(ds)]);ax.set_title(ds,pad=45)
    save(fig,'E2_detected_undetected_sdi','Identity-weighted detected fraction = sum(observed SDIs)/sum(theoretical SDIs) within dataset/class, using the same selected pairs as E1. Complement is undetected. This is distinct from the PSM-weighted coverage boxplots.')

    for name,metric,ylabel,title in [
        ('F_diagnostic_cleavage_density','mean_cleavage_density','Diagnostic cleavage density','Diagnostic cleavage density'),
        ('G_theoretical_fragment_overlap','mean_pair_jaccard','Mean pairwise Jaccard','Theoretical fragment overlap')]:
        fig,axes=plt.subplots(1,2,figsize=(15,6.5),layout='constrained')
        for ax,ds in zip(axes,DATASETS):
            box(ax,geometry[geometry.dataset.eq(ds)],metric,ylabel);ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1]);ax.set_title(ds)
        fig.suptitle(title,fontsize=17)
        save(fig,name,'PSM-level mean across the frozen true–alternative candidate pairs; separate datasets, original composition-labelled fragment/cleavage definitions. Median/IQR, 1.5 IQR whiskers, outliers hidden.')

    summaries=[]
    for source,metrics in [(q,['nearest_candidate_distance',*['unique_sdi_coverage','mean_pairwise_sdi_coverage','minimum_pairwise_sdi_coverage']]),(geometry,['mean_cleavage_density','mean_pair_jaccard'])]:
        for metric in metrics:
            summary=source.groupby(['dataset','disagreement_class'])[metric].agg(psms='size',nonmissing='count',mean='mean',median='median',q1=lambda v:v.quantile(.25),q3=lambda v:v.quantile(.75)).reset_index()
            summaries.append(summary.assign(metric=metric))
    table('distribution_summaries.csv',pd.concat(summaries,ignore_index=True))
    assert all(base.digest(r['path'])==r['sha256'] for r in SOURCES)
    config=dict(datasets=list(DATASETS),methods=base.METHODS,classes=CL,
        vote_cutoffs='9 / 7–8 / 5–6 / ≤4',display='Separate dataset panels; no ten-dataset pooling or macro summaries',
        typography='No panel letter/number labels; normal font weight; minimum 13 pt',
        partial_strong_psms=len(selected),total_psms=len(q),source_inventory=SOURCES,
        theory_and_accepted_peak_matches='Frozen audited values reused without reprocessing spectra',
        verification='Votes and per-class correct/total counts independently reproduced from nine frozen method predictions; all source SHA256 unchanged')
    (OUT/'configs/analysis_config.json').write_text(json.dumps(config,indent=2)+'\n')
    pd.DataFrame([dict(check='two_dataset_scope_only',passed=True),dict(check='frozen_votes_and_accuracy_reproduced',passed=True),dict(check='selected_pair_keys_and_counts_valid',passed=True),dict(check='source_hashes_unchanged',passed=True),dict(check='no_text_outside_canvas',passed=True)]).to_csv(OUT/'audits/validation_checks.csv',index=False)
    shutil.copy2(__file__,OUT/'scripts'/Path(__file__).name)
    report='<!doctype html><meta charset="utf-8"><title>Figure 2: two major datasets</title><style>body{font:16px Arial;margin:30px;max-width:1600px}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style><h1>Figure 2: PXD000138 and PXD031171</h1><p>All summaries are recalculated after restricting the cohort to these two datasets. Four original vote classes and nine methods are retained. Independent dataset panels; no ten-dataset aggregate values. Partial and Strong PSMs: 16,844 and 4,947.</p>'
    report+=counts.to_html(index=False)
    for figure in FIGURES:
        report+=f'<h2>{figure["figure"]}</h2><img src="../figures/{figure["figure"]}.png"><p>{html.escape(figure["caption"])}</p>'
    (OUT/'reports/FIGURE2_TWO_DATASET_REPORT.html').write_text(report)
    print('COMPLETE',OUT,flush=True)


if __name__=='__main__':main()
