"""Select and freeze a transferable scorer using the two development datasets."""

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
import sys
import json
import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from scipy.stats import beta

OUT = DATA / "Figure5_Final"
ROOT = DATA
MAIN = ROOT / 'results/manuscript_figures/main'
FIG1 = MAIN / 'Figure1_Benchmark/ten_dataset_v2'
DEV = ['PXD000138', 'PXD031171']
TARGETS = [.005, .01, .02, .05]
K = 'psm_id'
C = 'leakage_cluster'
sys.path.insert(0, str(CODE / 'pipelines/external_evaluation/validation'))
sys.path.insert(0, str(CODE / 'src/phosloc'))
from pipelines.external_evaluation.validation.recover_tp import ARCHIVE, METHODS, S, load_scores


def table(frame, name):
    frame.to_csv(OUT / (name + '.tsv'), sep='\t', index=False, na_rep='NA')


def fit(x, truth, train):
    scale = x[train].std(axis=0)
    scale[scale < 1e-10] = 1
    model = LogisticRegression(C=1, max_iter=1000).fit(x[train] / scale, truth[train])
    assert model.n_iter_.max() < 1000
    return model.coef_[0] / scale


def center(frame, terms):
    return frame[terms].to_numpy(float) - frame.groupby(K, sort=False)[terms].transform('mean').to_numpy()


def outcomes(frame, score, native_calls=None):
    a = frame[[K, 'site', 'true_position']].assign(score=score)
    a = a.sort_values([K, 'score', 'site'], ascending=[True, False, True])
    group = a.groupby(K, sort=False)
    margin = (a.set_index(K).groupby(level=0).score.apply(lambda s: s.iloc[0] - s.iloc[1])).rename('margin')
    top = a.loc[a.score.eq(group.score.transform('max'))].groupby(K).site.agg('|'.join)
    if native_calls is not None:
        actual = native_calls.reindex(top.index)
        assert actual.notna().all()
        agree = [set(a.split('|')) == set(b.split('|')) for a,b in zip(top, actual)]
        margin = margin.where(agree)
        top = actual
    truth = group.true_position.first().reindex(top.index).astype(str)
    return pd.DataFrame({'top_set':top, 'unique':~top.str.contains('|', regex=False),
                         'correct':top.eq(truth), 'margin':margin})


def apply_cal(cal, margin):
    return pd.Series(np.interp(margin.to_numpy(float), cal['x'], cal['y']), index=margin.index)


def thresholds(pred, meta, condition):
    eligible = pred.loc[pred.unique & pred.confidence.notna()].join(meta[[C]])
    n_family_total = meta[C].nunique()
    records = []
    for target in TARGETS:
        record = dict(condition=condition, target=target, threshold=np.nan, accepted=0,
                      errors=0, accepted_families=0, error_families=0,
                      empirical_error=np.nan, family_error_upper=np.nan,
                      development_heldout_psms=len(meta), development_heldout_families=n_family_total,
                      status='Insufficient development confidence support')
        for threshold in sorted(eligible.confidence.unique()):
            a = eligible.loc[eligible.confidence.ge(threshold)]
            groups = a.assign(wrong=~a.correct).groupby(C).wrong.any()
            k, m = len(groups), int(groups.sum())
            risk = (~a.correct).mean()
            upper = beta.ppf(.95, m + 1, k - m) if k > m else 1.
            if len(a) >= 50 and risk <= target and upper <= target:
                record.update(threshold=threshold, accepted=len(a), errors=int((~a.correct).sum()),
                              accepted_families=k, error_families=m, empirical_error=risk,
                              family_error_upper=upper, status='Frozen')
                break
        records.append(record)
    return records


def main():
    feature_path = ARCHIVE / 'source_feature_definitions/candidate_features.parquet'
    blocks_path = ARCHIVE / 'source_feature_definitions/blocks.json'
    blocks = json.loads(blocks_path.read_text())
    terms = ['native_score', *blocks['T'], *blocks['MT']]
    frame = pd.read_parquet(feature_path, columns=[K,'site','dataset','fold','true_position',C] + terms[1:])
    original = pd.read_parquet(S / 'original.parquet')
    train_psms = frame.loc[frame.fold.gt(0)].drop_duplicates(K).set_index(K).sort_index()
    folds = {}
    for i, (_, valid) in enumerate(GroupKFold(5).split(train_psms, groups=train_psms[C])):
        folds.update(dict.fromkeys(train_psms.index[valid], i))
    val_rows, oof_calls = [], {}
    matrices = {}
    for method in METHODS:
        native = original.loc[original.method.eq(method)]
        a = frame.merge(load_scores(native, method), on=[K,'site'], validate='one_to_one').sort_values([K,'site'])
        assert len(a) == len(frame)
        x = center(a, terms)
        assert np.isfinite(x).all()
        y = a.site.eq(a.true_position.astype(str)).to_numpy()
        fold = a[K].map(folds).fillna(-1).to_numpy(int)
        scores = np.full(len(a), np.nan)
        for i in range(5):
            valid = fold == i
            scores[valid] = (x[valid] @ fit(x, y, (fold >= 0) & ~valid)).round(12)
        assert np.isfinite(scores[fold >= 0]).all()
        oot = outcomes(a.loc[fold >= 0], scores[fold >= 0])
        native = native.set_index(K, verify_integrity=True)
        eval_frame = train_psms.join(oot.correct.rename('enhanced')).join(native.correct.rename('original'))
        for ds,g in eval_frame.groupby('dataset'):
            val_rows.append(dict(method=method,strategy='T',dataset=ds,n=len(g),original=g.original.mean(),
                                 enhanced=g.enhanced.mean(),delta=(g.enhanced.astype(int)-g.original.astype(int)).mean()))
        oof_calls[method] = oot
        matrices[method] = a, x, y, native
    val = pd.DataFrame(val_rows)
    selection = val.groupby('method')[['enhanced','delta']].mean().sort_values(['enhanced','delta'],ascending=False)
    method = selection.index[0]
    table(val, 'development_grouped_validation')
    a,x,y,native = matrices[method]
    weight = fit(x,y,a.fold.gt(0).to_numpy())
    train = a.fold.gt(0).to_numpy()
    held = a.fold.lt(0).to_numpy()
    configurations, receipts, predictions = {}, [], []
    for condition in ('Original','Enhanced'):
        if condition == 'Enhanced':
            oof = oof_calls[method]
            validation = outcomes(a.loc[held], (x[held] @ weight).round(12))
        else:
            oof = outcomes(a.loc[train], a.loc[train,'native_score'], native.top_isoform_sets)
            validation = outcomes(a.loc[held], a.loc[held,'native_score'], native.top_isoform_sets)
            assert (validation.correct == native.correct.reindex(validation.index)).all()
        observed = oof.loc[oof.unique & oof.margin.notna()]
        model = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(observed.margin, observed.correct.astype(int))
        cal = {'x':model.X_thresholds_.tolist(), 'y':model.y_thresholds_.tolist()}
        validation['confidence'] = apply_cal(cal, validation.margin)
        validation.loc[~validation.unique, 'confidence'] = np.nan
        estimates = thresholds(validation, native.loc[validation.index], condition)
        configurations[condition] = dict(calibration=cal, thresholds={str(r['target']):r['threshold'] if np.isfinite(r['threshold']) else None for r in estimates})
        receipts.extend(estimates)
        predictions.append(validation.assign(condition=condition,dataset=native.dataset,cluster=native[C]).reset_index())
    table(pd.DataFrame(receipts),'frozen_thresholds')
    table(pd.concat(predictions,ignore_index=True),'development_confidence_validation')
    provenance = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [feature_path,blocks_path,S/'original.parquet']}
    config = dict(development_datasets=DEV, method=method, enhancement='T', terms=terms,
                  weights=weight.tolist(), solver={'C':1,'max_iter':1000}, rounding_decimals=12,
                  selection='Restrict to T with reconstructable frozen external features, then maximize equal-weight dataset strict accuracy in pooled five-fold GroupKFold on development peptide families, break ties by paired gain',
                  confidence_procedure='Isotonic top-1 minus top-2 margin on unique grouped development calls; validate thresholds on frozen Figure 4 held-out families; require at least 50 accepted and one-sided 95% exact family-any-error upper bound at or below target',
                  native_tie_policy='Use archived complete native top sets; require exact numeric top-set agreement for confidence',
                  conditions=configurations, provenance_sha256=provenance)
    (OUT/'frozen_configuration.json').write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')
    print(selection.to_string()); print(pd.DataFrame(receipts).to_string(index=False))


if __name__ == '__main__':
    main()
