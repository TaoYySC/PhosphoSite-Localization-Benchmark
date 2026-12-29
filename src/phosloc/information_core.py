"""Information descriptors only: no candidate ranking, localization scores, or FLR."""
from __future__ import annotations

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

import itertools
import numpy as np
from scipy.stats import rankdata

TOL=.02
IDENT=1e-6

def nodes_from_fragments(frags, sites):
    idx={s:i for i,s in enumerate(sites)}
    fs=sorted(frags,key=lambda f:f['theoretical_mz'])
    mz=[]; masks=[]; values=[]
    for f in fs:
        mass=float(f['theoretical_mz']); v=float(f['predicted_intensity'])
        if not np.isfinite(v) or v<0: raise ValueError('invalid intensity')
        if not mz or mass-mz[-1]>IDENT:
            mz.append(mass);masks.append(0);values.append(np.zeros(len(sites)))
        ci=idx[str(f['candidate_id'])];masks[-1]|=1<<ci;values[-1][ci]+=v
    return np.asarray(mz),np.asarray(masks,dtype=np.int64),np.asarray(values).reshape(-1,len(sites))

def union_masks(mz,masks,radius):
    out=masks.copy()
    lo=np.searchsorted(mz,mz-radius);hi=np.searchsorted(mz,mz+radius,side='right')
    for j in np.flatnonzero(hi-lo>1): out[j]=np.bitwise_or.reduce(masks[lo[j]:hi[j]])
    return out

def nearest(mz,query_mz):
    if not len(mz) or not len(query_mz): return np.full(len(mz),-1,dtype=int)
    ii=np.searchsorted(query_mz,mz);right=np.clip(ii,0,len(query_mz)-1);left=np.clip(ii-1,0,len(query_mz)-1)
    jj=np.where(abs(query_mz[right]-mz)<abs(query_mz[left]-mz),right,left)
    return np.where(abs(query_mz[jj]-mz)<=TOL,jj,-1)

def peak_alignment(mz,masks,represented,query):
    """Every actual peak is assigned once. Specificity includes zero-intensity alternatives."""
    qm=query[:,0];lo=np.searchsorted(mz,qm-TOL);hi=np.searchsorted(mz,qm+TOL,side='right')
    full=[];rep=[];peakids=[];assigned=[];represented_peak=[]
    for q in np.flatnonzero(hi>lo):
        js=np.arange(lo[q],hi[q]); pm=int(np.bitwise_or.reduce(masks[js]))
        rjs=js[represented[js]];has=bool(len(rjs))
        full.append(pm);rep.append(pm if has else 0);peakids.append(q);represented_peak.append(has)
        assigned.append(int(js[np.argmin(abs(mz[js]-qm[q]))]))
    return dict(full=np.asarray(full,dtype=np.int64),rep=np.asarray(rep,dtype=np.int64),peakids=np.asarray(peakids,dtype=int),assigned=np.asarray(assigned,dtype=int),represented=np.asarray(represented_peak,dtype=bool))

def pair_counts(masks,k):
    pairs=np.asarray(list(itertools.combinations(range(k),2)),dtype=int)
    if not len(pairs): return pairs,np.array([],dtype=int)
    bits=(masks[:,None] & (1<<np.arange(k))[None,:])!=0
    return pairs,np.sum(bits[:,pairs[:,0]] != bits[:,pairs[:,1]],axis=0)

def ambiguity(masks,k):
    sig=((masks[:,None]&(1<<np.arange(k))[None,:])!=0).T
    _,sz=np.unique(sig,axis=0,return_counts=True)
    return len(sz),float(np.sum(sz**2)/k)

def auc(x,y):
    n1=int(y.sum());n0=len(y)-n1
    if not n1 or not n0:return np.nan
    return float((rankdata(x)[y].sum()-n1*(n1+1)/2)/(n1*n0))

def layer_metrics(frags,sites,query,truth):
    mz,pm,iv=nodes_from_fragments(frags,sites);k=len(sites);full=(1<<k)-1
    support=iv.sum(1)>0
    rm=union_masks(mz,pm,2*TOL)
    # Represented MASS information uses chemical masks, not positive-only masks.
    represented=np.where(support,rm,0)
    peaks=peak_alignment(mz,pm,support,query)
    pairs,pc=pair_counts(rm,k);_,rc=pair_counts(represented,k);_,oc=pair_counts(peaks['rep'],k)
    _,ac=pair_counts(peaks['full'],k)
    dg=(rm>0)&(rm<full);rp=(peaks['rep']>0)&(peaks['rep']<full);ap=(peaks['full']>0)&(peaks['full']<full)
    nj=nearest(mz,query[:,0]);hit=nj>=0
    # Unrepresented: a diagnostic peak compatible with schema masses but no represented mass.
    unrep=ap&~peaks['represented']
    ti=sites.index(truth) if truth in sites else None
    truecounts=np.full(len(pairs),np.nan);wrongcounts=truecounts.copy()
    if ti is not None:
        for z,(a,b) in enumerate(pairs):
            if ti not in (a,b):continue
            alt=b if a==ti else a
            t=(peaks['rep']&(1<<ti))!=0;w=(peaks['rep']&(1<<alt))!=0
            truecounts[z]=np.sum(t&~w);wrongcounts[z]=np.sum(w&~t)
    result=dict(n_candidates=k,n_candidate_pairs=len(pairs),n_annotation_events=len(frags),n_nonzero_annotations=sum(f['predicted_intensity']>0 for f in frags),n_genuine_zero_annotations=sum(f['predicted_intensity']==0 for f in frags),n_mass_nodes_potential=len(mz),n_mass_nodes_represented=int(support.sum()),n_diagnostic_potential=int(dg.sum()),n_diagnostic_represented=int((dg&support).sum()),n_experimental_diagnostic_peaks=int(rp.sum()),n_native_available_diagnostic_peaks=int(ap.sum()),n_unrepresented_diagnostic_peaks=int(unrep.sum()),n_matched_diagnostic_nodes=int((dg&support&hit).sum()),potential_pair_coverage=float(np.mean(pc>0)),represented_pair_coverage=float(np.mean(rc>0)),observed_pair_coverage=float(np.mean(oc>0)),available_observed_pair_coverage=float(np.mean(ac>0)),potential_evidence_per_pair=float(pc.mean()),represented_evidence_per_pair=float(rc.mean()),observed_evidence_per_pair=float(oc.mean()),n_remaining_observed_pairs=int(np.sum(oc==0)),potential_ambiguity_classes=ambiguity(rm,k)[0],observed_ambiguity_classes=ambiguity(peaks['rep'],k)[0],observed_mean_ambiguity_size=ambiguity(peaks['rep'],k)[1],truth_peak_advantage=float(np.nanmean(truecounts-wrongcounts)) if ti is not None else np.nan)
    shifted=[]
    for shift in [-10.,-5.,5.,10.]:
        h=nearest(mz+shift,query[:,0])>=0
        shifted.append(float(np.sum(dg&support&h)))
    result['shifted_diagnostic_matched_nodes']=float(np.mean(shifted))
    result['target_minus_shifted_matched_nodes']=result['n_matched_diagnostic_nodes']-np.mean(shifted)
    intern=dict(mz=mz,pm=pm,rm=rm,iv=iv,support=support,peaks=peaks,pairs=pairs,pc=pc,rc=rc,oc=oc,ac=ac,truecounts=truecounts,wrongcounts=wrongcounts)
    return result,intern

def observability(z,query,sites,truth):
    if truth not in sites:return [],{}
    ti=sites.index(truth); mz=z['mz'];iv=z['iv'][:,ti];present=(z['pm']&(1<<ti))!=0
    hit=nearest(mz,query[:,0])>=0
    dg=(z['rm']>0)&(z['rm']<((1<<len(sites))-1))
    rows=[];summary={}
    for kind,keep in [('all',present),('diagnostic',present&dg)]:
        x=iv[keep];y=hit[keep];summary['observability_auc_'+kind]=auc(x,y)
        if not len(x):continue
        ranks=rankdata(x,method='average')/len(x)
        bins=np.minimum((ranks*5).astype(int),4)
        for bi in range(5):
            b=(bins==bi)&(x>0)
            if b.any():rows.append(dict(fragment_set=kind,intensity_bin=f'Q{bi+1}',n_nodes=int(b.sum()),match_rate=float(y[b].mean())))
        b=x==0
        if b.any():rows.append(dict(fragment_set=kind,intensity_bin='Zero',n_nodes=int(b.sum()),match_rate=float(y[b].mean())))
    return rows,summary

def intensity_pairs(z,query,sites,truth,rng,nshuffle=32):
    """Relative-intensity contrasts on fixed common numerical mass nodes.

    Both candidate profiles use the same nodes and experiment. Joint permutation
    preserves candidate differences and their abundance while removing node alignment.
    No candidate is selected and contrasts never enter localization scores.
    """
    results=[];mz=z['mz'];pm=z['pm'];iv=z['iv'];k=len(sites)
    near=nearest(mz,query[:,0]);unique=np.ones(len(mz),bool)
    # Restrict to isolated nodes: no overlapping match windows or duplicated peak reuse.
    if len(mz)>1:
        close=np.diff(mz)<=2*TOL;unique[:-1]&=~close;unique[1:]&=~close
    for a,b in z['pairs']:
        shared=((pm&(1<<a))!=0)&((pm&(1<<b))!=0)&(iv[:,a]>0)&(iv[:,b]>0)&unique
        ix=np.flatnonzero(shared);m=len(ix)
        rec=dict(candidate_a=sites[a],candidate_b=sites[b],truth_in_pair=truth in (sites[a],sites[b]),n_common_mass_nodes=m,n_common_matched_nodes=0,intensity_TV=np.nan,n_relative_intensity_differences=0,n_observed_ratio_contrasts=0,intensity_direction_balance=np.nan,shuffle_direction_balance=np.nan,direction_above_shuffle=np.nan,uniform_TV=0.,uniform_observed_ratio_contrasts=0)
        if m<3:results.append(rec);continue
        p=iv[ix,a].copy();q=iv[ix,b].copy();p/=p.sum();q/=q.sum();tv=.5*abs(p-q).sum()
        rec['intensity_TV']=float(tv);rec['n_relative_intensity_differences']=int(np.sum(abs(p-q)>.01));rec['intensity_discriminable_001']=tv>=.01;rec['intensity_discriminable_005']=tv>=.05;rec['intensity_discriminable_010']=tv>=.10
        obs=np.flatnonzero(near[ix]>=0);rec['n_common_matched_nodes']=len(obs)
        # Ranks and ratio tests only on truly shared masses, with relative-intensity floor.
        usable=obs[(p[obs]>=1e-6)&(q[obs]>=1e-6)]
        if len(usable)<2:results.append(rec);continue
        u,v=np.triu_indices(len(usable),k=1);u=usable[u];v=usable[v]
        lp=np.log(p);lq=np.log(q);e=np.zeros(m);e[obs]=query[near[ix[obs]],1]
        er=np.log(e[u]/e[v]);ar=lp[u]-lp[v];br=lq[u]-lq[v]
        valid=abs(ar-br)>=np.log(2)
        rec['n_observed_ratio_contrasts']=int(valid.sum())
        if valid.any() and rec['truth_in_pair']:
            orient=1 if sites[a]==truth else -1
            margin=orient*(abs(er-br)-abs(er-ar))
            direction=np.sign(np.where(abs(margin)>1e-10,margin,0))
            balance=float(direction[valid].mean());rec['intensity_direction_balance']=balance
            rec['n_ratios_truth_supported']=int(np.sum(direction[valid]>0));rec['n_ratios_alternative_supported']=int(np.sum(direction[valid]<0));rec['n_ratios_tied']=int(np.sum(direction[valid]==0))
            controls=[]
            for _ in range(nshuffle):
                perm=rng.permutation(m);ap=lp[perm[u]]-lp[perm[v]];bp=lq[perm[u]]-lq[perm[v]]
                ok=(abs(ap-bp)>=np.log(2))&(p[perm[u]]>=1e-6)&(q[perm[u]]>=1e-6)&(p[perm[v]]>=1e-6)&(q[perm[v]]>=1e-6)
                mar=orient*(abs(er-bp)-abs(er-ap))
                if ok.any():controls.append(float(np.sign(np.where(abs(mar)>1e-10,mar,0))[ok].mean()))
            rec['n_valid_shuffles']=len(controls)
            if nshuffle>0 and len(controls)>=int(nshuffle*.75):
                rec['shuffle_direction_balance']=float(np.mean(controls));rec['direction_above_shuffle']=balance-rec['shuffle_direction_balance']
        results.append(rec)
    return results

def enhancement_layers(frags,sites,sequence,policy='ST',oxidation=''):
    """Port native loss50/bud100 equations, with explicit component controls.

    R Budding shifts ALL positive ions, including NH3/H2O channels, and fills
    b/y/bp/yp zeros. ST-only phosphate handling follows benchmark msp script.
    """
    from phosloc.predictors import iter_native_fragments
    from adapters.deepflr.benchmark import candidate_decoration
    from phosloc.prediction_config import DEEPMS2_RAW_CHANNELS
    by={s:{} for s in sites}
    for f in frags:
        v=by[f['candidate_id']].setdefault(f['channel'],np.zeros(len(sequence)-1));v[f['fragment_ordinal']-1]=f['predicted_intensity']
    out={name:[] for name in ['raw','NL50','Budding100','NL50_Budding100','support_only','intensity_only']}
    for s in sites:
        dec=candidate_decoration(sequence,s,oxidation);base=by[s];nl={c:v.copy() for c,v in base.items()}
        do_loss=all(sequence[int(t)-1] in 'ST' for t in s.split(',')) if policy=='ST' else True
        if do_loss:
            for c in ['b1','b2','y1','y2']:
                loss=c[0]+'p'+c[1];nl[loss]=np.zeros(len(sequence)-1)
                for no in range(1,len(sequence)):
                    contains=any(dec[t]==1 for t in (range(no) if c[0]=='b' else range(len(sequence)-no,len(sequence))))
                    if contains:nl[loss][no-1]=base[c][no-1]*.5;nl[c][no-1]*=.5
        def bud(ions,fill=True,reweight=True):
            top=max(v.max() for v in ions.values());res={c:v.copy() for c,v in ions.items()}
            for c,v in res.items():
                fillch=c in ['b1','b2','y1','y2','bp1','bp2','yp1','yp2']
                keep=v>0
                if reweight:v[keep]=v[keep]*.9+top*.1
                if fill and fillch:v[~keep]=top*.1
            return res
        layers={'raw':base,'NL50':nl,'Budding100':bud(base),'NL50_Budding100':bud(nl),'support_only':bud(nl,reweight=False),'intensity_only':bud(nl,fill=False)}
        for name,ions in layers.items():
            # Component controls relative to NL50. No new Fig3A families added.
            out[name].extend(iter_native_fragments(sequence,s,dec,{c:v.tolist() for c,v in ions.items()},list(ions),name,True))
    return out
