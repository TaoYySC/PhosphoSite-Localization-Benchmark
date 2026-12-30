"""Native-rule U2OS site counts for Original/T/P/TP across the tools that provide candidate-level scores.

For each tool the enhancement is a logistic model fitted on the harmonized PXD000138/PXD031171
training spectra (9,883 PSMs). Its inputs are that tool's native candidate score and the shared
73-term theoretical/predicted-fragment feature matrix, each centred within the spectrum. No U2OS
information enters the fits. Counts are native-rule coverage, not matched protein-site FLR.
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
import json
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = DATA / "figure5_real_dataset_flr/native_rule_coverage"
ROOT = DATA
NINE = ROOT / "results/PXD023665/nine_tools"
NATIVE = ROOT / "figure5_real_dataset_flr/native_recovery"
HARM = ROOT / "figure5_plan_a/deep_replay/harmonized"
MAIN = ROOT / "results/manuscript_figures/main"
F4 = MAIN / "Figure4_Condition_Dependent_Information_Utilization"
TARGET = MAIN / "Figure4_Targeted_Diagnostic_Information_Utilization"
K = "psm_id"
STRATS = ["Original", "T", "P", "TP"]
sys.path.insert(0, str(CODE / "src/phosloc"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipelines.external_evaluation.u2os.count_u2os_sites import attach_sites, read_map, read_psm, from_locked, unique_top_from_summary, parse_site  # noqa: E402


# ---------------------------------------------------------------- U2OS native candidate scores
def u2os_scores(psm):
    spec = psm.set_index("spectrum_id").psm_id
    out = {}

    def by_spectrum(path, site_col, score_col, **kw):
        t = pd.read_table(path, usecols=["spectrum_id", site_col, score_col], low_memory=False, **kw)
        t["psm_id"] = t.spectrum_id.map(spec)
        t = t.rename(columns={site_col: "site", score_col: "native_score"})
        return t[[K, "site", "native_score"]]

    out["PhosphoRS"] = by_spectrum(NINE / "01_phosphors/candidate_scores.tsv", "candidate_sites", "isoform_probability")
    out["AScorePro"] = by_spectrum(NINE / "02_ascorepro/candidates.tsv", "candidate_sites", "raw_score")
    out["PhosSight"] = by_spectrum(NINE / "06_phossight/localization/candidate_scores.tsv", "candidate_sites", "score")
    d = pd.read_table(NINE / "DeepRescore2_frozen_pretrained/PXD023665/full/candidate_scores.tsv",
                      usecols=["spectrum_id", "candidate_sites", "probability_unnormalized"])
    d["native_score"] = d.probability_unnormalized / d.groupby("spectrum_id").probability_unnormalized.transform("sum")
    d["psm_id"] = d.spectrum_id.map(spec)
    out["DeepRescore2"] = d.rename(columns={"candidate_sites": "site"})[[K, "site", "native_score"]]
    f = pd.read_table(NINE / "04_deepflr/candidate_scores.tsv", usecols=["spectrum_id", "candidate_sites", "raw_score"])
    f["psm_id"] = f.spectrum_id.map(spec)
    out["DeepFLR"] = f.rename(columns={"candidate_sites": "site", "raw_score": "native_score"})[[K, "site", "native_score"]]
    runs = sorted(p for p in (NINE / "03_ptmprophet").iterdir() if p.is_dir())
    pt = pd.concat([pd.read_table(r / "benchmark/site_probabilities.tsv", usecols=["spectrum_id", "position", "probability"]) for r in runs])
    pt["psm_id"] = pt.spectrum_id.map(spec)
    out["PTMProphet"] = pt.rename(columns={"position": "site", "probability": "native_score"})[[K, "site", "native_score"]]
    lp = pd.read_table(NATIVE / "luci/PXD023665/all_scores.debug", low_memory=False)
    lp = lp[lp.isDecoy.eq(0)].copy()
    parts = lp.specId.str.rsplit(".", n=3, expand=True)
    key = dict(zip(zip(psm.run_id, psm.spectrum_id.str.split('scan=').str[1].astype(int)), psm.psm_id))
    lp["psm_id"] = [key[(r, int(s))] for r, s in zip(parts[0], parts[1])]
    lp["site"] = [next(i for i, ch in enumerate(p, 1) if ch in "sty") for p in lp.curPermutation]
    out["LuciPHOr2"] = lp.rename(columns={"score": "native_score"})[[K, "site", "native_score"]]
    dm = pd.read_table(NINE / "DeepMS2-phospho/PXD023665/full/spectral_matching.result.csv", sep=",")
    p = dm.spectrum.str.rsplit(".", n=2, expand=True)
    dm["psm_id"] = [key.get((r, int(s))) for r, s in zip(p[0], p[1])]

    def ox_positions(pep):
        pos, n = [], 0
        for ch in pep.replace("*", ""):
            if ch == "@":
                pos.append(n)
            else:
                n += 1
        return ";".join(map(str, pos))

    dm["ox"] = dm.peptide.map(ox_positions)
    dm["site"] = dm.peptide.str.replace("@", "", regex=False).str.find("*")
    oxs = pd.read_table(NINE / "inference/benchmark_psm.tsv", usecols=["psm_id", "oxidation_sites"]).set_index("psm_id").oxidation_sites.fillna("")
    dm = dm[dm.ox.eq(dm.psm_id.map(oxs))]  # keep the oxidation variant that matches the searched PSM
    an = pd.read_table(ROOT / "results/PXD023665/andromeda/full/benchmark/candidate_scores.tsv",
                       usecols=["psm_id", "candidate_sites", "raw_score"])
    out["Andromeda"] = an.rename(columns={"candidate_sites": "site", "raw_score": "native_score"})[[K, "site", "native_score"]]
    iso = _read_prosit_isoforms(
        ROOT / "Figure5_Prosit_Workspace/runs/PXD023665/output/results/percolator/localize_scores/rescore.percolator.psms.txt")
    local = psm[[K, "run_id", "spectrum_id", "peptide_sequence"]].copy()
    local["raw_file"] = local.run_id
    local["native_scan"] = local.spectrum_id.str.split("scan=").str[1].astype(int)
    out["Prosit-PTM"] = _candidate_prosit_scores(local, iso)
    out["DeepMS2"] = dm.rename(columns={"score": "native_score"})[[K, "site", "native_score"]].dropna(subset=[K])
    for name, frame in out.items():
        frame["site"] = frame.site.astype(int)
        assert not frame.duplicated([K, "site"]).any(), name
    return out


# ---------------------------------------------------------------- training
ALL_METHODS = ["PhosphoRS", "AScorePro", "PTMProphet", "LuciPHOr2", "DeepFLR", "DeepMS2", "PhosSight", "DeepRescore2", "Andromeda", "Prosit-PTM"]
SCORE_FIELD = {"Andromeda": "raw_score", "AScorePro": "raw_score", "DeepFLR": "raw_score", "DeepMS2": "raw_score", "DeepRescore2": "score",
               "LuciPHOr2": "raw_score", "PTMProphet": "probability", "PhosSight": "score", "PhosphoRS": "isoform_probability"}


def _phospho_site(modified):
    sequence = str(modified).strip("_.")
    residue, sites, index = 0, [], 0
    while index < len(sequence):
        if sequence.startswith("[UNIMOD:21]", index):
            sites.append(residue)
            index += len("[UNIMOD:21]")
        elif sequence[index] == "[":
            index = sequence.find("]", index) + 1
        else:
            if sequence[index].isalpha() and sequence[index].isupper():
                residue += 1
            index += 1
    return sites


def _run_key(value):
    name = str(value)
    name = name[:-4] if name.endswith(".raw") else name
    return name[4:] if name.startswith("run_") else name


def _read_prosit_isoforms(path):
    iso = pd.read_csv(path, sep="\t", usecols=["PSMId", "filename", "score", "peptide"])
    iso["run_key"] = iso.filename.map(_run_key)
    iso["scan"] = iso.PSMId.str.extract(r"^run_.+?-(\d+)-", expand=False).astype(int)
    iso["sites"] = iso.peptide.map(_phospho_site)
    iso = iso[iso.sites.map(len).eq(1)].copy()
    iso["site"] = iso.sites.map(lambda sites: int(sites[0]))
    iso["sequence"] = iso.peptide.map(lambda peptide: __import__("re").sub(r"\[.*?\]", "", str(peptide).strip("_.")))
    return iso


def _candidate_prosit_scores(local, isoforms):
    local = local.assign(run_key=local.raw_file.map(_run_key), scan=local.native_scan.astype(int))
    merged = local[[K, "run_key", "scan", "peptide_sequence"]].merge(isoforms, on=["run_key", "scan"], how="inner")
    merged = merged[merged.sequence.eq(merged.peptide_sequence)]
    merged = merged.sort_values([K, "site", "score"], ascending=[True, True, False]).drop_duplicates([K, "site"])
    return merged[[K, "site"]].assign(native_score=merged.score.to_numpy())


def prosit_training_scores(ids):
    """Prosit-PTM Percolator localization scores from the paper-native 22PTM runs."""
    meta = pd.read_parquet(MAIN / "Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet",
                           columns=[K, "dataset", "raw_file", "native_scan", "peptide_sequence"],
                           filters=[(K, "in", ids)])
    runs = {
        "PXD000138": ROOT / "results/PXD000138/paper_localization_v1/full_96_runs",
        "PXD031171": ROOT / "results/PXD031171/paper_localization_v1/main_3_runs_unfiltered",
    }
    chunks = []
    for dataset, base in runs.items():
        iso = _read_prosit_isoforms(base / "output/results/percolator/localize_scores/rescore.percolator.psms.txt")
        chunks.append(_candidate_prosit_scores(meta[meta.dataset.eq(dataset)], iso))
    return pd.concat(chunks, ignore_index=True)


def load_scores(native, method):
    """Same logic as Figure4 all_native_tpe_accuracy.load_scores (re-implemented to avoid its import chain)."""
    chunks = []
    field = SCORE_FIELD[method]
    site = "position" if method == "PTMProphet" else "candidate_sites"
    for source, records in native.groupby("native_prediction_source"):
        path = Path(source) / "candidate_scores.tsv"
        cols = pd.read_csv(path, sep="\t", nrows=0).columns
        key = K if K in cols else "spectrum_id"
        table = pd.read_csv(path, sep="\t", usecols=[key, site, field], dtype={site: str})
        table = table[table[key].isin(records[key])].rename(columns={site: "site", field: "native_score"})
        if key != K:
            table = table.merge(records[[key, K]], on=key, validate="many_to_one")
        chunks.append(table[[K, "site", "native_score"]])
    return pd.concat(chunks, ignore_index=True).drop_duplicates()


def train_models(methods=None):
    names = json.load(open(HARM / "names.json"))
    old = json.load(open(ROOT / "figure5_two_benchmark_flr/weights.json"))
    cols = {s: [i for i, k in enumerate(names) if k in old["PXD000138_DeepFLR_" + s]] for s in ["T", "P", "TP"]}
    assert all(0 in c for c in cols.values())
    n = len(pd.read_parquet(HARM.parent / "all_candidates.parquet"))
    train = pd.read_parquet(HARM / "train.parquet")
    feats = np.load(HARM / "features.npy", mmap_mode="r")
    assert len(feats) == n + len(train)
    raw = np.asarray(feats[n:, 0]) - np.asarray(feats[n:, 1])
    split = pd.read_parquet(HARM / "split.parquet")
    ids = split[split.role == "train"][K].tolist()
    truth = pd.read_parquet(MAIN / "Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet",
                            columns=[K, "truth_sites"], filters=[(K, "in", ids)]).set_index(K).truth_sites.astype(int)
    y = train.site.eq(train[K].map(truth)).to_numpy()
    original = pd.read_parquet(TARGET / "input_manifest/original.parquet")
    models, coverage = {}, []
    for method in (methods or ALL_METHODS):
        native = original[original.method.eq(method) & original[K].isin(ids)]
        scores = prosit_training_scores(ids) if method == "Prosit-PTM" else load_scores(native, method)
        scores["site"] = scores.site.astype(int)
        frame = train[[K, "site"]].reset_index().merge(scores, on=[K, "site"], how="left")
        frame["site"] = frame.site.astype(int)
        keep = frame.groupby(K).native_score.transform(lambda s: s.notna().all()).to_numpy()
        coverage.append(dict(method=method, train_psms=frame[K].nunique(), complete_psms=frame.loc[keep, K].nunique()))
        x = raw.copy()
        ns = frame.native_score.to_numpy(float)
        ns = ns - pd.Series(ns).groupby(frame[K].to_numpy()).transform("mean").to_numpy()
        x[:, 0] = ns
        m = {}
        for s in ["T", "P", "TP"]:
            z = x[keep][:, cols[s]]
            sd = z.std(0)
            sd[sd < 1e-10] = 1
            fit = LogisticRegression(C=1, max_iter=1000).fit(z / sd, y[keep])
            assert fit.n_iter_[0] < 1000
            w = np.zeros(73)
            w[cols[s]] = fit.coef_[0] / sd
            m[s] = w
        models[method] = m
        print("trained", method, coverage[-1], flush=True)
    for path, new in [("nine_tools_training_coverage.tsv", pd.DataFrame(coverage)),
                      ("nine_tools_enhancement_weights.tsv", pd.DataFrame(
                          [dict(method=m, strategy=s, feature=n_, weight=v) for m, d in models.items() for s, w in d.items() for n_, v in zip(names, w)]))]:
        if (HERE / path).exists():
            old = pd.read_table(HERE / path)
            new = pd.concat([old[~old.method.isin(new.method.unique())], new], ignore_index=True)
        new.to_csv(HERE / path, sep="\t", index=False)
    return models


# ---------------------------------------------------------------- scoring and counting
def score_u2os(models, scores, keys, feats):
    results = {}
    for method, m in models.items():
        s = scores[method]
        frame = keys[[K, "site"]].copy()
        frame["site"] = frame.site.astype(int)
        frame["row"] = np.arange(len(frame))
        frame = frame.merge(s, on=[K, "site"], how="left")
        complete = frame.groupby(K).native_score.transform(lambda x: x.notna().all()).to_numpy()
        x = feats.copy() - pd.DataFrame(feats).groupby(keys[K].to_numpy()).transform("mean").to_numpy()
        ns = frame.sort_values("row").native_score.to_numpy(float)
        ns = ns - pd.Series(ns).groupby(keys[K].to_numpy()).transform("mean").to_numpy()
        x[:, 0] = ns
        out = pd.DataFrame({K: keys[K].to_numpy(), "site": keys.site.astype(int).to_numpy(),
                            "Original": frame.sort_values("row").native_score.to_numpy(float), "complete": complete})
        for strat in ["T", "P", "TP"]:
            out[strat] = np.where(complete, (np.nan_to_num(x) @ m[strat]).round(12), np.nan)
        results[method] = out
    return results


def unique_top(table, strat, psm, allowed=None):
    t = table[table.complete & table[strat].notna()]
    if allowed is not None:
        t = t[t[K].isin(allowed)]
    t = t.sort_values([K, strat], ascending=[True, False]).copy()
    t["rank"] = t.groupby(K).cumcount()
    first = t[t["rank"].eq(0)].set_index(K)
    second = t[t["rank"].eq(1)].set_index(K)[strat]
    gap = first[strat] - second.reindex(first.index)
    top = first[gap.gt(0)].reset_index()[[K, "site"]]
    top = top.merge(psm[[K, "peptide_sequence", "run_id"]], on=K)
    return top[[K, "peptide_sequence", "run_id", "site"]]


def accepted_sets(psm):
    sets = {}
    locked = NATIVE / "locked_calls.parquet"
    for m in ["PTMProphet", "LuciPHOr2"]:
        for t, label in [("0.01", "native 1%"), ("0.05", "native 5%")]:
            sets[(m, label)] = from_locked(locked, m, "pass_" + t, psm)
    for t, label in [("0.01", "native 1%"), ("0.05", "native 5%")]:
        sets[("DeepFLR", label)] = from_locked(NATIVE / "bio_psm_calls.tsv.gz", "DeepFLR biological feasibility", "pass_" + t, psm)
    sets[("PhosphoRS", "P>0.75")] = unique_top_from_summary(
        NINE / "01_phosphors/localization_summary.tsv", psm, "top_isoform_sets",
        lambda d: d.tie_count.eq(1), lambda d: pd.to_numeric(d.top_probability, errors="coerce") > 0.75)
    sets[("AScorePro", "AScore>=19")] = unique_top_from_summary(
        NINE / "02_ascorepro/localization_summary.tsv", psm, "top_isoform_sets",
        lambda d: d.top_tie_count.eq(1), lambda d: pd.to_numeric(d.top_score, errors="coerce") >= 19)
    sets[("Andromeda", "P>0.75")] = unique_top_from_summary(
        ROOT / "results/PXD023665/andromeda/full/benchmark/localization_summary.tsv", psm, "top_isoform_sets",
        lambda d: d.top_tie_count.eq(1), lambda d: pd.to_numeric(d.localization_probability, errors="coerce") > 0.75)
    prosit = u2os_scores(psm)["Prosit-PTM"]
    top = prosit.native_score.eq(prosit.groupby(K).native_score.transform("max"))
    unique = prosit[top].groupby(K).site.agg(["size", "first"])
    unique = unique[unique["size"].eq(1)].rename(columns={"first": "site"}).reset_index()
    sets[("Prosit-PTM", "unique top")] = unique.merge(psm[[K, "peptide_sequence", "run_id"]], on=K)[
        [K, "peptide_sequence", "run_id", "site"]]
    sets[("PhosSight", "score>0.75")] = unique_top_from_summary(
        NINE / "06_phossight/localization/localization_summary.tsv", psm, "predicted_sites",
        lambda d: d.tie_count.eq(1), lambda d: pd.to_numeric(d.top_score, errors="coerce") > 0.75)
    dr = psm.merge(pd.read_table(NINE / "DeepRescore2_frozen_pretrained/PXD023665/full/standardized_predictions.tsv", low_memory=False),
                   on="psm_id", validate="1:1")
    keep = dr.successfully_predicted.astype(str).str.lower().isin(["true", "1"]) & (pd.to_numeric(dr.localization_probability, errors="coerce") > 0.75)
    c = dr.loc[keep, ["psm_id", "peptide_sequence", "run_id", "predicted_sites"]].copy()
    c["site"] = c.predicted_sites.map(parse_site)
    sets[("DeepRescore2", "P>0.75")] = c[c.site.notna()][["psm_id", "peptide_sequence", "run_id", "site"]]
    dm = psm.merge(pd.read_table(NINE / "DeepMS2-phospho/PXD023665/full/standardized_predictions.tsv", low_memory=False), on="psm_id", validate="1:1")
    keep = dm.successfully_predicted.astype(str).str.lower().isin(["true", "1"])
    c = dm.loc[keep, ["psm_id", "peptide_sequence", "run_id", "predicted_sites"]].copy()
    c["site"] = c.predicted_sites.map(parse_site)
    sets[("DeepMS2", "unique call")] = c[c.site.notna()][["psm_id", "peptide_sequence", "run_id", "site"]]
    return sets


def main():
    psm = read_psm()
    mapping = read_map()
    keys = pd.read_parquet(HERE / "u2os_feature_keys.parquet")
    feats = np.load(HERE / "u2os_features73.npy")
    assert len(keys) == len(feats) == 324788 and not keys.decoy.any()
    cache = HERE / "nine_tools_models.pkl"
    models = pickle.load(open(cache, "rb")) if cache.exists() else {}
    missing = [m for m in ALL_METHODS if m not in models]
    if missing:
        models.update(train_models(missing))
        pickle.dump(models, open(cache, "wb"))
    scores = u2os_scores(psm)
    cover = []
    for m, s in scores.items():
        got = keys[[K, "site"]].astype({"site": int}).merge(s, on=[K, "site"], how="left")
        cover.append(dict(method=m, candidates=len(keys), scored=int(got.native_score.notna().sum()),
                          psms=keys[K].nunique(), complete_psms=int(got.groupby(K).native_score.apply(lambda x: x.notna().all()).sum())))
    pd.DataFrame(cover).to_csv(HERE / "nine_tools_u2os_score_coverage.tsv", sep="\t", index=False)
    print(pd.DataFrame(cover).to_string(index=False), flush=True)
    scored = score_u2os(models, scores, keys, feats)
    sets = accepted_sets(psm)
    rows, calls_out = [], []
    for method, table in scored.items():
        for (m, rule), accepted in sets.items():
            if m != method:
                continue
            allowed = set(accepted[K])
            for strat in STRATS:
                if strat == "Original":
                    calls = accepted.copy()
                    label = "native call"
                    # recomputed top from native candidate scores on the same PSM set
                    recomputed = unique_top(table.assign(Original=table.Original), "Original", psm, allowed)
                    for lab, c in [("native call", calls), ("native score top", recomputed)]:
                        r = attach_sites(c, mapping)
                        rows.append(dict(method=method, rule=rule, strategy="Original", call_source=lab, accepted_psms=r[K].nunique(),
                                         unique_peptide_sites=r.peptide_site.nunique(), unique_protein_sites=r.protein_site.nunique()))
                        calls_out.append(r.assign(method=method, rule=rule, strategy="Original", call_source=lab)[[ "method","rule","strategy","call_source",K,"protein_site","peptide_site"]])
                else:
                    c = unique_top(table, strat, psm, allowed)
                    r = attach_sites(c, mapping)
                    rows.append(dict(method=method, rule=rule, strategy=strat, call_source="enhanced top", accepted_psms=r[K].nunique(),
                                     unique_peptide_sites=r.peptide_site.nunique(), unique_protein_sites=r.protein_site.nunique()))
                    calls_out.append(r.assign(method=method, rule=rule, strategy=strat, call_source="enhanced top")[["method","rule","strategy","call_source",K,"protein_site","peptide_site"]])
            print("done", method, rule, flush=True)
        for strat in STRATS:
            c = unique_top(table, strat, psm, None)
            r = attach_sites(c, mapping)
            rows.append(dict(method=method, rule="no cutoff (sensitivity)", strategy=strat, call_source="top",
                             accepted_psms=r[K].nunique(), unique_peptide_sites=r.peptide_site.nunique(), unique_protein_sites=r.protein_site.nunique()))
            calls_out.append(r.assign(method=method, rule="no cutoff (sensitivity)", strategy=strat, call_source="top")[["method","rule","strategy","call_source",K,"protein_site","peptide_site"]])
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "nine_tools_native_rule_tpe_counts.tsv", sep="\t", index=False)
    pd.concat(calls_out, ignore_index=True).to_csv(HERE / "nine_tools_native_rule_tpe_calls.tsv.gz", sep="\t", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
