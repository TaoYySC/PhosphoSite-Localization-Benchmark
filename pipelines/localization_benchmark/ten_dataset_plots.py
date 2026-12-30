"""Standalone Figure 1 artwork; no panel letters or combined manuscript plate."""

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
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/phosloc"))
import pipelines.localization_benchmark.ten_dataset_accuracy as core
from phosloc.dataset_palette import DATASET_COLORS

# Performance artwork uses independent results from the two largest cohorts.
PERFORMANCE_DATASETS = ('PXD000138', 'PXD031171')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':'black',
    'axes.labelsize':9.5,'axes.titlesize':10,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'legend.fontsize':8.5,'legend.title_fontsize':9,'axes.linewidth':.8,
    'axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,
    'axes.titleweight':'normal','axes.labelweight':'normal','figure.facecolor':'white','axes.facecolor':'white'})

def read(name):
    p=core.OUT/'summaries'/name
    frame = pd.read_csv(p) if p.exists() and p.stat().st_size>1 else None
    if frame is not None and not name.startswith('dataset_'):
        if 'dataset' in frame:
            frame = frame[frame.dataset.isin(PERFORMANCE_DATASETS)].copy()
        if 'test_dataset' in frame:
            frame = frame[frame.test_dataset.isin(PERFORMANCE_DATASETS) &
                          frame.development_dataset.isin(PERFORMANCE_DATASETS)].copy()
    return frame

def save(fig,name,description):
    out=core.OUT/'figures';out.mkdir(parents=True,exist_ok=True)
    (out/name).parent.mkdir(parents=True,exist_ok=True)
    # Use each plot's content-driven canvas; no global A4 size override.
    width_mm,height_mm=fig.get_size_inches()*25.4
    minimum_font=getattr(fig,'_minimum_font_pt',8.5)
    for label in fig.findobj(Text):
        if label.get_fontsize()<minimum_font:label.set_fontsize(minimum_font)
    if not getattr(fig,'_manual_layout',False):
        if fig.legends:
            for legend in fig.legends:legend.set_bbox_to_anchor((.5,.015))
            fig.tight_layout(rect=(0,.18,1,1),pad=.9)
        else:fig.tight_layout(pad=.9)
    fig.canvas.draw()
    visible_fonts=[t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    renderer=fig.canvas.get_renderer();outside=[]
    undrawn_tick_labels=set()
    for axis in fig.axes:
        for coordinate in [axis.xaxis,axis.yaxis]:
            lower,upper=sorted(coordinate.get_view_interval())
            for tick in coordinate.get_major_ticks()+coordinate.get_minor_ticks():
                if not lower-1e-10<=tick.get_loc()<=upper+1e-10:
                    undrawn_tick_labels.update([tick.label1,tick.label2])
    for text in fig.findobj(Text):
        if text in undrawn_tick_labels or not text.get_visible() or not text.get_text().strip():continue
        bounds=text.get_window_extent(renderer)
        if bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > fig.bbox.width+1 or bounds.y1 > fig.bbox.height+1:
            outside.append(text.get_text())
    for ext in ['png','svg','pdf']:fig.savefig(out/(name+'.'+ext),dpi=600,facecolor='white')
    plt.close(fig)
    (core.OUT/'plot_data'/f'{name.replace("/","_")}_caption.json').write_text(json.dumps(dict(description=description,
        historical_images_overwritten=False,method_colors=core.COLORS,
        print_width_mm=width_mm,print_height_mm=height_mm,minimum_font_pt=min(visible_fonts),
        text_outside_canvas=outside,
        layout_policy='Content-driven canvas; no fixed A4 constraints',
        placement='Native figure dimensions; choose manuscript placement after layout review.'),indent=2)+'\n')

def bars(ax,frame,value,scale=100):
    """One observed value per method in a single dataset; no aggregation or SD."""
    values=frame.set_index('method')[value].reindex(core.METHODS)*scale
    x=np.arange(len(core.METHODS))
    ax.bar(x,values,color=[core.COLORS[m] for m in core.METHODS],width=.70)
    ax.set_xticks(x,core.METHODS,rotation=48,ha='right',rotation_mode='anchor')
    ax.set_ylim(0,105 if scale==100 else float(values.max())*1.15)
    return values

def workflow():
    fig,ax=plt.subplots(figsize=(180/25.4,95/25.4));ax.axis('off')
    labels=['10 synthetic datasets','RAW processing and\npeptide identification','Independent T1/T2/T3 truth\nand physical spectrum mapping',
        'Unified PSMs and\ncanonical candidates','9 localization methods','PSM and site evaluation\nConfidence and runtime']
    positions=[(.01,.61),(.35,.61),(.69,.61),(.69,.10),(.35,.10),(.01,.10)]
    for i,(label,(x,y)) in enumerate(zip(labels,positions)):
        ax.add_patch(FancyBboxPatch((x,y),.29,.28,boxstyle='round,pad=.008',fc='white',ec='black',lw=.8,transform=ax.transAxes))
        ax.text(x+.145,y+.14,label,ha='center',va='center',fontsize=8.5,transform=ax.transAxes)
        if i<5:
            nx,ny=positions[i+1]
            start=(x+.30,y+.14) if i<2 else (x+.145,y-.01) if i==2 else (x-.01,y+.14)
            end=(nx-.01,ny+.14) if i<2 else (nx+.145,ny+.29) if i==2 else (nx+.30,ny+.14)
            ax.annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=.9))
    save(fig,'workflow','Actual ten-dataset nine-method workflow; truth and eligibility remain separate.')

def dataset_details():
    """Show all ten input cohorts together, plus a four-panel card per dataset."""
    frame=pd.read_parquet(core.OUT/'plot_data/dataset_peptide_composition.parquet')
    scale=read('dataset_scale.csv').set_index('dataset')
    datasets=[d for d in core.DATASETS if d in set(frame.dataset)]
    palette=plt.get_cmap('tab10');y=np.arange(len(datasets))
    distributions=[];descriptions=[]
    for dataset in datasets:
        part=frame[frame.dataset.eq(dataset)];n=len(part)
        descriptions.append(dict(dataset=dataset,input_psms=n,unique_sequences=part.sequence.nunique(),
            length_min=int(part.length.min()),length_q1=part.length.quantile(.25),length_median=part.length.median(),
            length_q3=part.length.quantile(.75),length_max=int(part.length.max()),
            candidate_sty_min=int(part.candidate_site_count.min()),candidate_sty_median=part.candidate_site_count.median(),
            candidate_sty_max=int(part.candidate_site_count.max())))
        for feature in ['length','charge','candidate_site_count']:
            for value,count in part[feature].value_counts().sort_index().items():
                distributions.append(dict(dataset=dataset,feature=feature,value=int(value),psms=int(count),fraction=count/n))
    core.write('dataset_description_summary.csv',descriptions)
    core.write('dataset_characteristics_distributions.csv',distributions,'plot_data')
    fig,axes=plt.subplots(2,2,figsize=(180/25.4,155/25.4))
    ax=axes[0,0];counts=scale.reindex(datasets).input_psms
    ax.barh(y,counts,color=[palette(i) for i in y]);ax.set_yticks(y,datasets);ax.invert_yaxis()
    ax.set_xlabel('Input PSMs');ax.set_title('PSM count');ax.set_xlim(0,counts.max()*1.3)
    for i,n in enumerate(counts):ax.text(n+counts.max()*.025,i,f'{int(n):,}',va='center',fontsize=8.5)
    ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    ax=axes[0,1]
    ax.boxplot([frame[frame.dataset.eq(d)].length for d in datasets],vert=False,tick_labels=datasets,showfliers=False)
    ax.invert_yaxis();ax.set_xlabel('Residues');ax.set_title('Peptide length')
    for ax,key,groups,title in [(axes[1,0],'precursor_charge_bin',['2+','3+','≥4+'],'Precursor charge'),
                               (axes[1,1],'candidate_site_bin',['2','3–4','5–6','≥7'],'Candidate STY sites')]:
        counts=pd.crosstab(frame.dataset,frame[key]).reindex(index=datasets,columns=groups,fill_value=0)
        fractions=counts.div(counts.sum(axis=1),axis=0)*100;left=np.zeros(len(datasets))
        for i,group in enumerate(groups):
            ax.barh(y,fractions[group],left=left,color=palette(i),label=group);left+=fractions[group].to_numpy()
        ax.set_yticks(y,datasets);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Input PSMs (%)');ax.set_title(title)
        ax.legend(frameon=False,ncol=len(groups),loc='upper center',bbox_to_anchor=(.5,-.16),handlelength=1,columnspacing=.7)
    save(fig,'dataset_characteristics_overview','All ten full frozen input cohorts, separately normalized by dataset; no PSM pooling. Length boxes: median/IQR and 1.5 IQR whiskers, outliers hidden. Candidate STY counts use the frozen legal candidate set.')
    for index,dataset in enumerate(datasets):
        part=frame[frame.dataset.eq(dataset)];n=len(part)
        fig,axes=plt.subplots(2,2,figsize=(180/25.4,130/25.4))
        ax=axes[0,0];ax.bar(['Input PSMs'],[n],color=palette(index),width=.45)
        ax.set_ylim(0,n*1.25);ax.text(0,n*1.03,f'{n:,}',ha='center',fontsize=10)
        ax.set_ylabel('Count');ax.set_title(dataset)
        ax=axes[0,1];bins=np.arange(part.length.min()-.5,part.length.max()+1.5)
        ax.hist(part.length,bins=bins,weights=np.full(n,100/n),color=palette(index),edgecolor='white',linewidth=.3)
        ax.set_xlabel('Peptide length (residues)');ax.set_ylabel('Input PSMs (%)')
        ax=axes[1,0];counts=part.charge.value_counts().sort_index()
        ax.bar([f'{int(c)}+' for c in counts.index],counts/n*100,color=palette(index))
        ax.set_xlabel('Precursor charge');ax.set_ylabel('Input PSMs (%)');ax.set_ylim(0,100)
        ax=axes[1,1];counts=part.candidate_site_count.value_counts().sort_index()
        ax.bar(counts.index,counts/n*100,color=palette(index))
        ax.set_xlabel('Candidate STY site count');ax.set_ylabel('Input PSMs (%)')
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        save(fig,f'dataset_details/{dataset}_characteristics',f'{dataset}: all {n:,} frozen input PSMs, not only the nine-method intersection. Exact charge and candidate-site counts retained. Histograms are PSM weighted, not unique-sequence weighted.')

def dataset_plots():
    scale=read('dataset_scale.csv')
    p=core.OUT/'plot_data/dataset_peptide_composition.parquet'
    if scale is None or not p.exists():return
    f=pd.read_parquet(p);datasets=[d for d in core.DATASETS if d in set(f.dataset)]
    for value,label in [('input_psms','Input PSMs'),('unique_phosphopeptidoforms','Unique phosphopeptidoforms'),('unique_phosphosites','Unique peptide-coordinate sites')]:
        s=scale.set_index('dataset').reindex(datasets);fig,ax=plt.subplots(figsize=(8,3.8));ax.bar(datasets,s[value],color='#4E79A7')
        ax.set_ylabel(label);ax.tick_params(axis='x',rotation=50);save(fig,'dataset_characteristics_'+value,'All ten frozen input cohorts; no protein mapping inferred.')
    colors=plt.get_cmap('tab10')
    for value,label in [('length','Peptide length (residues)'),('candidate_site_count','Candidate site count'),('minimum_candidate_site_distance','Minimum adjacent candidate distance (residues)')]:
        fig,ax=plt.subplots(figsize=(7.5,4.2))
        for j,ds in enumerate(datasets):
            x=np.sort(f.loc[f.dataset==ds,value].dropna());ax.step(x,np.arange(1,len(x)+1)/len(x)*100,where='post',color=colors(j),label=ds,lw=1.2)
        ax.set_xlabel(label);ax.set_ylabel('Cumulative PSMs (%)');ax.legend(frameon=False,ncol=1,fontsize=8.5,loc='upper left',bbox_to_anchor=(1.01,1));save(fig,'dataset_characteristics_'+value,'Empirical staircase distributions; all PSMs retained.')
    for value,label in [('precursor_charge_bin','Precursor charge'),('phosphorylation_multiplicity_bin','Phosphorylation multiplicity')]:
        counts=pd.crosstab(f.dataset,f[value]).reindex(datasets).fillna(0);percent=counts.div(counts.sum(axis=1),axis=0)*100
        fig,ax=plt.subplots(figsize=(8,4));bottom=np.zeros(len(datasets))
        for j,col in enumerate(percent):ax.bar(datasets,percent[col],bottom=bottom,color=colors(j),label=col);bottom+=percent[col].to_numpy()
        ax.set_ylim(0,100);ax.set_ylabel('PSMs (%)');ax.tick_params(axis='x',rotation=50);ax.legend(title=label,frameon=False,fontsize=8)
        save(fig,'dataset_characteristics_'+value,'PSM-weighted composition; counts and normalization saved separately.')
    comp=f.groupby('dataset')[['pS','pT','pY']].sum().reindex(datasets);comp=comp.div(comp.sum(axis=1),axis=0)*100
    fig,ax=plt.subplots(figsize=(8,4));bottom=np.zeros(len(datasets))
    for label,color in zip(comp,['#4E79A7','#F28E2B','#59A14F']):ax.bar(datasets,comp[label],bottom=bottom,color=color,label=label);bottom+=comp[label].to_numpy()
    ax.set_ylabel('True phosphorylation site events (%)');ax.tick_params(axis='x',rotation=50);ax.legend(frameon=False);save(fig,'dataset_characteristics_phosphorylation_residue_composition','Truth-site events; unique-peptidoform weighted composition is also saved.')
    fig,ax=plt.subplots(figsize=(8,4));ax.boxplot([f[f.dataset==d].candidate_peptidoform_count for d in datasets],tick_labels=datasets,showfliers=False)
    ax.set_ylabel('Candidate peptidoform count');ax.tick_params(axis='x',rotation=50);save(fig,'dataset_characteristics_candidate_peptidoform_count','Actual canonical candidate enumeration, not inferred from STY count.')
    spectral=read('dataset_spectral_evidence.csv')
    if spectral is not None:
        for value,label in [('backbone_cleavage_coverage','Backbone cleavage coverage'),('observed_sdi_coverage','Observed SDI coverage')]:
            fig,ax=plt.subplots(figsize=(8,4));parts=[spectral[spectral.dataset==d][value].dropna() for d in datasets]
            ax.boxplot(parts,tick_labels=datasets,showfliers=False);ax.set_ylabel(label);ax.tick_params(axis='x',rotation=50)
            save(fig,'dataset_characteristics_'+value,'Retrospective truth-relative evidence; intact b/y (HCD/CID) or c/z-dot (ETD), charge<=2 with explicit phosphate and nonphosphorylation masses; fixed 0.02 Da matching.')

def accuracy_by_method(summary):
    accuracy = (summary.pivot(index='method', columns='dataset', values='common_accuracy')
                .reindex(index=core.METHODS, columns=list(PERFORMANCE_DATASETS)) * 100)
    order = accuracy.mean(axis=1, skipna=False).sort_values(ascending=False, kind='stable').index
    return accuracy.loc[order]


def localization_accuracy():
    summary = read('localization_accuracy_by_dataset.csv')
    if summary is None:
        return
    accuracy = accuracy_by_method(summary)

    # A4 portrait content width; methods run left to right as grouped columns.
    fig, ax = plt.subplots(figsize=(180 / 25.4, 92 / 25.4))
    fig._minimum_font_pt = 8
    fig._manual_layout = True
    positions = np.arange(len(accuracy))
    width = 0.32
    spacing = 0.42
    for index, dataset in enumerate(PERFORMANCE_DATASETS):
        values = accuracy[dataset]
        offset = (index - 0.5) * spacing
        ax.bar(positions + offset, values, width=width,
               color=DATASET_COLORS[dataset], label=dataset)

    # Horizontal labels; lift the higher value when a pair is too close to sit side by side.
    for i, method in enumerate(accuracy.index):
        values = [float(accuracy.loc[method, dataset]) for dataset in PERFORMANCE_DATASETS]
        label_y = [value + 1.6 if np.isfinite(value) else np.nan for value in values]
        if all(np.isfinite(values)) and abs(values[0] - values[1]) < 6:
            higher = 0 if values[0] >= values[1] else 1
            label_y[higher] = values[higher] + 6.0
        for index, value in enumerate(values):
            if not np.isfinite(value):
                continue
            offset = (index - 0.5) * spacing
            ax.text(positions[i] + offset, label_y[index], f'{value:.1f}',
                    ha='center', va='bottom', fontsize=8)

    ax.set_xticks(positions, accuracy.index, rotation=28, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Localization accuracy (%)')
    ax.set_ylim(0, 104)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlim(-0.55, len(accuracy) - 0.45)
    ax.tick_params(axis='both', labelsize=8)
    ax.yaxis.label.set_size(9)
    ax.legend(ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.14),
              fontsize=8, handlelength=1.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.30, top=0.86)
    save(fig, 'localization_accuracy',
         'Common-cohort localization accuracy for nine methods, shown as grouped columns by dataset. '
         'Methods are ordered left to right by descending equal-weight mean accuracy across both datasets. '
         'Bars use nine-method common evaluable PSMs within each dataset and the declared method configurations. '
         f'PXD000138 is cobalt blue ({DATASET_COLORS["PXD000138"]}) and '
         f'PXD031171 is amber ({DATASET_COLORS["PXD031171"]}).')


def accuracy_and_coverage():
    localization_accuracy()
    coverage=read('localization_coverage_by_dataset.csv')
    if coverage is not None:
        fig,axes=plt.subplots(1,2,figsize=(12.4,5.2),sharey=True)
        for ax,ds in zip(axes,PERFORMANCE_DATASETS):
            left=np.zeros(len(core.METHODS))
            for status,color in zip(['Unique localization','Tied localization','Unsupported PSM','Other missing or invalid result','Unresolved tie status'],['#4E79A7','#F28E2B','#E15759','#9D9D9D','#B07AA1']):
                v=coverage[coverage.dataset.eq(ds)&coverage.status.eq(status)].set_index('method').fraction.reindex(core.METHODS)*100
                ax.barh(core.METHODS,v,left=left,color=color,label=status);left+=v.to_numpy()
            ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Full input PSMs (%)');ax.set_title(ds)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
        save(fig,'localization_coverage','Separate full-input state proportions for PXD000138 and PXD031171. Validity and actual native configuration define coverage.')

def flr():
    f=read('flr_retention_curve_data.csv')
    if f is None:return
    fig,axes=plt.subplots(1,2,figsize=(14,5.7),sharey=True)
    fig._minimum_font_pt=13
    fig.suptitle('Localization yield across empirical FLR thresholds',fontsize=22,y=.985)
    for ax,ds in zip(axes,PERFORMANCE_DATASETS):
        for m in core.METHODS:
            z=f[(f.dataset==ds)&(f.method==m)].sort_values('retained')
            ax.plot(z.empirical_flr*100,z.retention*100,lw=2.2,color=core.COLORS[m],label=m)
        ax.set_xlim(0,10);ax.set_ylim(0,100)
        ax.set_xticks(np.arange(0,11,2));ax.set_yticks(np.arange(0,101,20))
        ax.set_title(ds,fontsize=21,pad=14)
        ax.set_xlabel('Empirical FLR (%)',fontsize=19,labelpad=10)
        ax.tick_params(axis='both',labelsize=16,colors='#444444',length=6,width=1.4,pad=6)
        for side in ['left','bottom']:
            ax.spines[side].set_color('#555555');ax.spines[side].set_linewidth(1.5)
        for x in [1,5]:ax.axvline(x,color='#B5B5B5',ls='--',lw=1.3,zorder=0)
    axes[0].set_ylabel('Retained full-cohort PSMs (%)',fontsize=19,labelpad=10)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='center left',ncol=1,frameon=False,fontsize=15,
               bbox_to_anchor=(.775,.49),handlelength=1.7,handletextpad=.6,labelspacing=.5)
    fig.subplots_adjust(left=.09,right=.76,bottom=.17,top=.83,wspace=.10)
    fig._manual_layout=True
    save(fig,'flr_retention','Reference-style layout with a shared title, grey axes/reference lines, and a right-hand legend. Raw cumulative native-confidence threshold trajectories, in descending score order with complete equal-score blocks; empirical FLR can decrease locally, so curves may backtrack. No smoothing, envelope substitution, extrapolation or truth-based within-block selection. Full-input denominators are the eligible PSM cohorts of each dataset. All nine current methods and their actual curve coordinates are retained. Fixed-FLR maximum achievable retention remains in flr_retention_threshold_summary.csv. PSM empirical FLR is whole-isoform error rate.')

def site_metric_bars(panels, methods, ylabel, name, description, layout='vertical'):
    """Compare the datasets within each panel."""
    positions = np.arange(len(methods))
    width = 0.29
    spacing = 0.33
    if layout == 'horizontal':
        # Keep the original height and double the original width for side-by-side panels.
        width_mm = 340
        height_mm = 45 * len(panels) + 25
        fig, axes = plt.subplots(1, len(panels), figsize=(width_mm / 25.4, height_mm / 25.4),
                                 sharey=True)
        fig._minimum_font_pt = 9
        label_size = 9
        title_size = 10
        ylabel_size = 10
    else:
        width_mm = 170
        height_mm = 45 * len(panels) + 25
        fig, axes = plt.subplots(len(panels), 1, figsize=(width_mm / 25.4, height_mm / 25.4),
                                 sharex=True, sharey=True)
        fig._minimum_font_pt = 9
        label_size = 9
        title_size = 10
        ylabel_size = 10
    axes = np.atleast_1d(axes)
    fig._manual_layout = True
    for ax, (frame, metric, title) in zip(axes, panels):
        values = frame.pivot(index='method', columns='dataset', values=metric).reindex(methods)
        for index, dataset in enumerate(PERFORMANCE_DATASETS):
            ax.bar(positions + (index - 0.5) * spacing, values[dataset] * 100,
                   width=width, color=DATASET_COLORS[dataset], label=dataset)
        ax.set_title(title, pad=5, fontsize=title_size)
        ax.set_ylim(0, 105)
        ax.set_yticks(np.arange(0, 101, 25))
        ax.set_xlim(-0.55, len(methods) - 0.45)
        ax.tick_params(axis='both', labelsize=label_size)
    if layout == 'horizontal':
        for ax in axes:
            ax.set_xticks(positions, methods, rotation=30, ha='right', rotation_mode='anchor')
            ax.tick_params(axis='y', labelleft=True)
        axes[0].set_ylabel(ylabel, fontsize=ylabel_size)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, frameon=False, loc='upper center',
                   bbox_to_anchor=(0.53, 0.99), fontsize=label_size)
        fig.subplots_adjust(left=0.06, right=0.985, bottom=24 / height_mm, top=0.85, wspace=0.18)
    else:
        for ax in axes[:-1]:
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
        axes[-1].set_xticks(positions, methods, rotation=30, ha='right', rotation_mode='anchor')
        fig.supylabel(ylabel, x=0.024, fontsize=ylabel_size)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, frameon=False, loc='upper center',
                   bbox_to_anchor=(0.53, 0.99))
        fig.subplots_adjust(left=0.105, right=0.982, bottom=24 / height_mm,
                            top=0.89 if len(panels) == 3 else 0.85, hspace=0.35)
    save(fig, name, description + ' Bars are grouped by method and colored by dataset.'
         ' Method order follows the equal-weight two-dataset localization accuracy ranking.')


def site_comparisons():
    accuracy = read('localization_accuracy_by_dataset.csv')
    methods = accuracy_by_method(accuracy).index if accuracy is not None else core.METHODS
    recovery = read('site_recovery_by_dataset.csv')
    if recovery is not None:
        panels = [(recovery, 'site_precision', 'Site precision'),
                  (recovery, 'site_recall', 'Site recall'),
                  (recovery, 'site_f1', 'Site F1')]
        site_metric_bars(panels, methods, 'Site metric (%)', 'site_recovery_metrics',
                         'Peptide-coordinate sites are deduplicated within each dataset. '
                         'Declared method configurations are retained.')

    controlled = read('site_recovery_at_controlled_flr.csv')
    if controlled is not None:
        panels = [(controlled[controlled.target_site_flr.eq(alpha)], 'site_recall',
                   f'{alpha:.0%} site FLR') for alpha in (0.01, 0.05)]
        site_metric_bars(panels, methods, 'Site recall (%)', 'site_recovery_at_controlled_flr',
                         'Truth-retrospective maximum achievable site recall at each site FLR. '
                         'Site confidence is the maximum supporting PSM confidence, with complete '
                         'equal-confidence site blocks. Declared method configurations are retained.',
                         layout='horizontal')


def sites():
    site_comparisons()
    f=read('site_recovery_by_dataset.csv')
    if f is not None:
        fig,axes=plt.subplots(1,2,figsize=(12.4,4.9));fig._minimum_font_pt=12
        for ax,ds in zip(axes,PERFORMANCE_DATASETS):
            bars(ax,f[f.dataset.eq(ds)],'correct_unique_sites',scale=1)
            ax.set_title(ds);ax.set_ylabel('Correct unique sites')
        save(fig,'correct_unique_sites','Independent counts per major dataset, not pooled across dataset scales.')


def support_differences():
    support=read('site_recovery_by_psm_support.csv');overall=read('site_recovery_by_dataset.csv')
    if support is None or overall is None:return None
    result=support.merge(overall[['dataset','method','site_recall']].rename(columns={'site_recall':'overall_site_recall'}),
        on=['dataset','method'],validate='many_to_one')
    result['delta_recovery_pp']=(result.site_recall-result.overall_site_recall)*100
    result['low_support']=result.true_unique_sites<50
    core.write('site_recovery_by_psm_support_differences.csv',result)
    return result


def draw_difference_heatmap(ax,matrix,available,title):
    im=ax.imshow(np.ma.masked_invalid(matrix.to_numpy()),cmap='RdBu_r',vmin=-40,vmax=40,aspect='auto')
    ax.set_xticks(range(len(matrix.columns)),matrix.columns)
    ax.set_yticks(range(len(matrix)),matrix.index);ax.set_title(title,fontsize=14,pad=10)
    for i in range(len(matrix)):
        for j in range(len(matrix.columns)):
            value=matrix.iloc[i,j]
            exists=((available.method==matrix.index[i])&(available.group==matrix.columns[j])).any()
            label=f'{value:+.1f}' if np.isfinite(value) else 'LS' if exists else 'NA'
            ax.text(j,i,label,ha='center',va='center',fontsize=12,color='white' if abs(value)>24 else 'black')
    return im


def heatmaps():
    for dataset in PERFORMANCE_DATASETS:
        dataset_heatmaps(dataset)


def dataset_heatmaps(dataset):
    f=read('peptide_characteristics_stratification.csv');support=support_differences()
    if f is not None:f=f[f.dataset.eq(dataset)]
    if support is not None:support=support[support.dataset.eq(dataset)]
    groups=['1','2–3','4–10','≥11']
    support_matrix=None;support_available=None
    if support is not None:
        support_available=support.rename(columns={'psm_support':'group'})
        valid=support_available[support_available.primary_macro_dataset&~support_available.low_support]
        support_matrix=valid.set_index(['method','group']).delta_recovery_pp.unstack().reindex(index=core.METHODS,columns=groups)
        aggregate=valid[['dataset','method','group','site_recall','overall_site_recall','delta_recovery_pp','true_unique_sites']].copy()
        core.write(f'site_recovery_psm_support_difference_{dataset}.csv',aggregate)
    if f is not None:
        keys=['peptide_length_bin','precursor_charge_bin','candidate_site_bin','candidate_peptidoform_bin','phosphorylation_residue_bin']
        titles=['Peptide length · accuracy','Precursor charge · accuracy','Candidate sites · accuracy','Candidate peptidoforms · accuracy','Phosphorylated residue · accuracy']
        bin_order=[['≤12','13–18','≥19'],['2+','3+','≥4+'],['2','3–4','5–6','≥7'],['2','3–5','6–10','≥11'],['pS','pT','pY']]
        fig,axes=plt.subplots(3,2,figsize=(12.6,11.4));fig._minimum_font_pt=12
        for ax,key,ordered,title in zip(axes.ravel(),keys,bin_order,titles):
            available=f[(f.feature==key)&f.primary_macro_dataset]
            g=available[~available.low_support]
            labels=ordered+[v for v in dict.fromkeys(available.group) if str(v) not in ordered]
            matrix=g.set_index(['method','group']).delta_accuracy_pp.unstack().reindex(index=core.METHODS,columns=labels)
            im=draw_difference_heatmap(ax,matrix,available,title)
        if support_matrix is not None:
            im=draw_difference_heatmap(axes.ravel()[5],support_matrix,support_available,'PSM support per site · site recovery')
            axes.ravel()[5].set_xlabel('Truth-supported PSM count per site',fontsize=12)
        fig.suptitle(dataset,fontsize=16,y=.995)
        fig.subplots_adjust(left=.19,right=.96,wspace=.93,hspace=.46,bottom=.16,top=.93)
        cax=fig.add_axes([.35,.055,.45,.018]);fig.colorbar(im,cax=cax,orientation='horizontal',label='Within-dataset difference (pp)')
        fig._manual_layout=True
        save(fig,f'peptide_characteristics_accuracy_{dataset}',f'{dataset}. '+'Single-dataset results with declared configurations; no cross-dataset averaging. Original five accuracy panels retained, including phosphorylated residue at bottom left: group common-cohort PSM accuracy minus overall common-cohort accuracy (n>=50 PSMs per dataset). Added sixth panel at bottom right: support-group site recall minus overall full-input site recall (n>=50 truth sites per dataset). Different endpoints are explicitly labeled; shared colors encode percentage-point differences, not absolute accuracy. LS=low support, NA=no data. Color range ±40 pp, annotations retain exact values. Horizontal shared colorbar below all six panels.')
    if support_matrix is not None:
        fig,ax=plt.subplots(figsize=(8.2,5.6));fig._minimum_font_pt=12
        im=draw_difference_heatmap(ax,support_matrix,support_available,f'{dataset} · Site recovery by PSM support')
        ax.set_xlabel('Truth-supported PSM count per site',fontsize=13)
        fig.colorbar(im,ax=ax,label='Delta site recall (pp)')
        save(fig,f'site_recovery_by_psm_support_{dataset}',f'{dataset}. '+'Single-dataset results with declared configurations: support-group site recall minus overall site recall, without cross-dataset averaging. Support groups fixed using full-input truth evidence. At least 50 unique truth sites per group/dataset, otherwise LS; empty groups NA. This is a relative-recovery heatmap, not absolute site recall. Underlying absolute results retained in site_recovery_by_psm_support.csv.')

def error_and_transfer():
    f=read('localization_error_distance_ecdf.csv')
    if f is not None:
        fig,axes=plt.subplots(1,2,figsize=(12.4,4.9),sharey=True)
        for ax,ds in zip(axes,PERFORMANCE_DATASETS):
            for m in core.METHODS:
                x=f[f.dataset.eq(ds)&f.method.eq(m)].set_index('distance').ecdf.sort_index()
                ax.step(x.index,x*100,where='post',color=core.COLORS[m],label=m)
            ax.set_title(ds);ax.set_xlabel('Localization error distance (residues)');ax.set_ylim(0,100)
        axes[0].set_ylabel('Cumulative errors (%)')
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,frameon=False,ncol=5)
        save(fig,'localization_error_distance','Single-phosphorylation errors; separate ECDFs for PXD000138 and PXD031171. Full distance range retained; deterministic tied-call policy preserved and flagged. Matched-error and random baselines saved separately.')
    f=read('confidence_threshold_transferability.csv')
    if f is not None:
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
        for ax,alpha in zip(axes,[.01,.05]):
            z=f[f.target_flr.eq(alpha)&f.status.eq('EVALUATED')]
            for dev,marker in [('PXD000138','o'),('PXD031171','^')]:
                sub=z[z.development_dataset==dev]
                for r in sub.itertuples():
                    if pd.notna(r.achieved_test_flr):ax.scatter(r.achieved_test_flr*100,core.METHODS.index(r.method),s=12+85*r.test_retention,marker=marker,color=core.COLORS[r.method],alpha=.7)
            ax.axvline(alpha*100,color='black',ls='--',lw=.7);ax.set_xlabel('Achieved empirical FLR (%)');ax.set_title(f'{alpha*100:.0f}% target FLR');ax.set_yticks(range(9),core.METHODS)
            for i,m in enumerate(core.METHODS):
                zero=int(((z.method==m)&z.retained_psms.eq(0)).sum())
                if zero:ax.text(1.02,i,f'zero: {zero}',transform=ax.get_yaxis_transform(),fontsize=7,va='center')
        axes[0].invert_yaxis()
        fig.legend([Line2D([],[],marker='o',color='black',ls=''),Line2D([],[],marker='^',color='black',ls='')],['PXD000138 development','PXD031171 development'],loc='lower center',bbox_to_anchor=(.5,-.04),ncol=2,frameon=False)
        save(fig,'confidence_threshold_transferability','o: PXD000138 development; triangle: PXD031171 development; point size: test retention. Incompatible variant/score profiles remain in CSV. Zero-retention counts are shown as text beside each row, never as 0% error points.')
    f=read('localization_reproducibility_within_raw.csv')
    if f is not None and len(f):
        fig,axes=plt.subplots(1,2,figsize=(12.4,5.2),sharey=True)
        for ax,ds in zip(axes,PERFORMANCE_DATASETS):
            left=np.zeros(9)
            for status,color in zip(['both_correct','same_incorrect','one_correct','different_incorrect'],['#4E79A7','#E15759','#F28E2B','#B07AA1']):
                x=f[f.dataset.eq(ds)&f.status.eq(status)].set_index('method').fraction.reindex(core.METHODS)*100
                ax.barh(core.METHODS,x,left=left,color=color,label=status.replace('_',' '));left+=x.to_numpy()
            ax.invert_yaxis();ax.set_title(ds);ax.set_xlabel('Comparable within-RAW PSM pairs (%)');ax.set_xlim(0,100)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,frameon=False,ncol=2)
        save(fig,'localization_reproducibility_within_raw','Separate PXD000138 and PXD031171 results. Supplementary within-RAW spectral consistency only, not verified independent technical replicates; groups equal-weighted within each dataset. Missing and non-unique ties excluded from comparable pairs and coverage reported.')

def plot_all():
    workflow();dataset_plots();dataset_details();accuracy_and_coverage();flr();sites();heatmaps();error_and_transfer()
