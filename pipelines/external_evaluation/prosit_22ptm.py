"""Figure 5D Prosit-PTM row with the paper-native 22PTM percolator scores on both training and U2OS data.

Training: harmonized PXD000138/PXD031171 training PSMs (9,883), candidate score = 22PTM percolator `score`
          from the Figure 4 runs; T/P/TP logistic models follow `nine_tools_tpe.train_models`.
Scoring:  PXD023665 candidates scored by the same 22PTM protocol (`runs/PXD023665`, transferred percolator weights).
Counts:   unique protein sites with the native "unique top" rule (Original, T, P, TP).
Outputs go to `figure5d_22ptm/` and leave the existing 40PTM result tables untouched.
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

import json
import os
import re
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

W = DATA / "Figure5_Prosit_Workspace"
ROOT = DATA
NATIVE_DIR = ROOT / "figure5_real_dataset_flr/native_rule_coverage"
sys.path.insert(0, str(CODE / "pipelines/external_evaluation/u2os"))
import pipelines.external_evaluation.u2os.nine_tools_tpe as nt  # noqa: E402

K = nt.K
OUT = W / "figure5d_22ptm"
PROSIT_RUNS = {
    "PXD000138": ROOT / "results/PXD000138/paper_localization_v1/full_96_runs",
    "PXD031171": ROOT / "results/PXD031171/paper_localization_v1/main_3_runs_unfiltered",
}
U2OS_DIR = W / "runs/PXD023665/output/results/percolator/localize_scores"


def phospho_site(modified):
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


def run_key(value):
    name = str(value)
    name = name[:-4] if name.endswith(".raw") else name
    return name[4:] if name.startswith("run_") else name


def read_isoforms(path):
    iso = pd.read_csv(path, sep="\t", usecols=["PSMId", "filename", "score", "peptide"])
    iso["run_key"] = iso.filename.map(run_key)
    iso["scan"] = iso.PSMId.str.extract(r"^run_.+?-(\d+)-", expand=False).astype(int)
    iso["sites"] = iso.peptide.map(phospho_site)
    iso = iso[iso.sites.map(len).eq(1)].copy()
    iso["site"] = iso.sites.map(lambda s: int(s[0]))
    iso["sequence"] = iso.peptide.map(lambda p: re.sub(r"\[.*?\]", "", str(p).strip("_.")))
    return iso


def candidate_scores(local, isoforms):
    """Attach each PSM (run, scan, peptide) to its isoform scores; one best score per (psm, site)."""
    local = local.assign(run_key=local.raw_file.map(run_key), scan=local.native_scan.astype(int))
    merged = local[[K, "run_key", "scan", "peptide_sequence"]].merge(isoforms, on=["run_key", "scan"], how="inner")
    merged = merged[merged.sequence.eq(merged.peptide_sequence)]
    merged = merged.sort_values([K, "site", "score"], ascending=[True, True, False]).drop_duplicates([K, "site"])
    return merged[[K, "site"]].assign(native_score=merged.score.to_numpy())


def training_scores(ids):
    psm = pd.read_parquet(nt.MAIN / "Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet",
                          columns=[K, "dataset", "raw_file", "native_scan", "peptide_sequence"], filters=[(K, "in", ids)])
    chunks = []
    for dataset, base in PROSIT_RUNS.items():
        iso = read_isoforms(base / "output/results/percolator/localize_scores/rescore.percolator.psms.txt")
        chunks.append(candidate_scores(psm[psm.dataset.eq(dataset)], iso))
    return pd.concat(chunks, ignore_index=True)


def train_model():
    names = json.load(open(nt.HARM / "names.json"))
    old = json.load(open(ROOT / "figure5_two_benchmark_flr/weights.json"))
    cols = {s: [i for i, k in enumerate(names) if k in old["PXD000138_DeepFLR_" + s]] for s in ["T", "P", "TP"]}
    n = len(pd.read_parquet(nt.HARM.parent / "all_candidates.parquet"))
    train = pd.read_parquet(nt.HARM / "train.parquet")
    feats = np.load(nt.HARM / "features.npy", mmap_mode="r")
    raw = np.asarray(feats[n:, 0]) - np.asarray(feats[n:, 1])
    split = pd.read_parquet(nt.HARM / "split.parquet")
    ids = split[split.role == "train"][K].tolist()
    truth = pd.read_parquet(nt.MAIN / "Figure1_Benchmark/ten_dataset_v2/plot_data/input_psms.parquet",
                            columns=[K, "truth_sites"], filters=[(K, "in", ids)]).set_index(K).truth_sites.astype(int)
    y = train.site.eq(train[K].map(truth)).to_numpy()
    scores = training_scores(ids)
    frame = train[[K, "site"]].reset_index().merge(scores, on=[K, "site"], how="left")
    keep = frame.groupby(K).native_score.transform(lambda s: s.notna().all()).to_numpy()
    coverage = dict(train_psms=int(frame[K].nunique()), complete_psms=int(frame.loc[keep, K].nunique()))
    print("training coverage", coverage, flush=True)
    x = raw.copy()
    ns = frame.native_score.to_numpy(float)
    x[:, 0] = ns - pd.Series(ns).groupby(frame[K].to_numpy()).transform("mean").to_numpy()
    model = {}
    for s in ["T", "P", "TP"]:
        z = x[keep][:, cols[s]]
        sd = z.std(0)
        sd[sd < 1e-10] = 1
        fit = LogisticRegression(C=1, max_iter=1000).fit(z / sd, y[keep])
        assert fit.n_iter_[0] < 1000
        w = np.zeros(73)
        w[cols[s]] = fit.coef_[0] / sd
        model[s] = w
        print("fit", s, "terms", len(cols[s]), flush=True)
    rows = [dict(strategy=s, feature=n_, weight=v) for s, w in model.items() for n_, v in zip(names, w)]
    pd.DataFrame(rows).to_csv(OUT / "prosit22_enhancement_weights.tsv", sep="\t", index=False)
    pd.DataFrame([coverage]).to_csv(OUT / "prosit22_training_coverage.tsv", sep="\t", index=False)
    return model


def u2os_scores(psm, keys):
    iso = read_isoforms(U2OS_DIR / "rescore.percolator.psms.txt")
    local = psm[[K, "run_id", "spectrum_id", "peptide_sequence"]].copy()
    local["raw_file"] = local.run_id
    local["native_scan"] = local.spectrum_id.str.split("scan=").str[1].astype(int)
    scores = candidate_scores(local, iso)
    got = keys[[K, "site"]].astype({"site": int}).merge(scores, on=[K, "site"], how="left")
    cover = dict(candidates=len(keys), scored=int(got.native_score.notna().sum()), psms=int(keys[K].nunique()),
                 complete_psms=int(got.groupby(K).native_score.apply(lambda x: x.notna().all()).sum()))
    print("U2OS coverage", cover, flush=True)
    pd.DataFrame([cover]).to_csv(OUT / "prosit22_u2os_score_coverage.tsv", sep="\t", index=False)
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    model = train_model()
    if "--train-only" in sys.argv:
        return
    psm = nt.read_psm()
    mapping = nt.read_map()
    keys = pd.read_parquet(NATIVE_DIR / "u2os_feature_keys.parquet")
    feats = np.load(NATIVE_DIR / "u2os_features73.npy")
    assert len(keys) == len(feats) == 324788
    scores = u2os_scores(psm, keys)
    table = nt.score_u2os({"Prosit-PTM": model}, {"Prosit-PTM": scores}, keys, feats)["Prosit-PTM"]
    table.to_parquet(OUT / "prosit22_u2os_candidate_scores.parquet")
    accepted = nt.unique_top(table, "Original", psm)
    allowed = set(accepted[K])
    rows, calls_out = [], []
    for strat in nt.STRATS:
        calls = accepted if strat == "Original" else nt.unique_top(table, strat, psm, allowed)
        source = "native call" if strat == "Original" else "enhanced top"
        r = nt.attach_sites(calls, mapping)
        rows.append(dict(method="Prosit-PTM", rule="unique top", strategy=strat, call_source=source,
                         accepted_psms=int(r[K].nunique()), unique_peptide_sites=int(r.peptide_site.nunique()),
                         unique_protein_sites=int(r.protein_site.nunique())))
        calls_out.append(r.assign(method="Prosit-PTM", rule="unique top", strategy=strat, call_source=source)[
            ["method", "rule", "strategy", "call_source", K, "protein_site", "peptide_site"]])
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "prosit22_native_rule_tpe_counts.tsv", sep="\t", index=False)
    pd.concat(calls_out, ignore_index=True).to_csv(OUT / "prosit22_native_rule_tpe_calls.tsv.gz", sep="\t", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
