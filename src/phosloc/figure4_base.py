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
import numpy as np, pandas as pd, json, hashlib, shutil, pickle

O = DATA / "results/manuscript_figures/main/Figure4_Targeted_Diagnostic_Information_Utilization"
M = O.parent
R = DATA
B = M / "figure3B_theoretical_fragment_ablation"
S = O / "input_manifest"
D = ["PXD000138", "PXD031171"]
K = "psm_id"
C = "leakage_cluster"


def digest(f):
    h = hashlib.sha256()
    with open(f, "rb") as a:
        for b in iter(lambda: a.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def snap(f, n):
    dest = S / n
    if not dest.exists():
        shutil.copyfile(f, dest)
        sha = digest(dest)
        assert sha == digest(f)
        with open(S / "sources.tsv", "a") as a:
            print(n, sha, f, sep="\t", file=a)
    return dest


def meta():
    return pd.read_csv(
        S / "partitions.csv", dtype={"true_position": str, "candidate_sites": str}
    )[
        [
            "dataset",
            K,
            C,
            "partition",
            "group",
            "true_position",
            "candidate_sites",
            "peptide_sequence",
            "spectrum_id",
        ]
    ]


def boot(g, values):
    idx, u = pd.factorize(g[C], sort=True)
    k = len(u)
    v = np.asarray(values, float).reshape(len(g), -1)
    a = np.zeros((k, v.shape[1]))
    np.add.at(a, idx, v)
    rng = np.random.default_rng(20261210)
    return np.vstack([a[rng.integers(k, size=(50, k))].sum(1) for _ in range(40)])


def calibrate(g, t):
    g = g[g.unique_call & g.confidence.notna()]
    minimum = int(np.ceil(-np.log(0.05) / t))
    fail = dict(
        threshold=np.nan, dev_n=0, dev_clusters=0, dev_flr=np.nan, dev_upper=np.nan
    )
    if g[C].nunique() < minimum:
        return fail
    for h in np.unique(np.quantile(g.confidence, np.linspace(0, 1, 51))):
        a = g[g.confidence >= h]
        e = 1 - a.correct.mean()
        if len(a) < 50 or a[C].nunique() < minimum or e > t:
            continue
        b = boot(a, np.c_[~a.correct, np.ones(len(a))])
        hi = np.quantile(b[:, 0] / b[:, 1], 0.975)
        if hi <= t:
            return dict(
                threshold=h,
                dev_n=len(a),
                dev_clusters=a[C].nunique(),
                dev_flr=e,
                dev_upper=hi,
            )
    return fail


if __name__ == "__main__":
    snap(B / "B0_1_reference_selection/partitions.csv", "partitions.csv")
    m = meta()
    assert m[K].is_unique and all(
        m.groupby(x).partition.nunique().max() == 1
        for x in [C, "peptide_sequence", "spectrum_id"]
    )
    x = pd.read_parquet(
        snap(
            M / "Figure1_Benchmark/ten_dataset_v2/plot_data/psm_evaluation.parquet",
            "evaluation.parquet",
        ),
        filters=[("dataset", "in", D)],
    )
    x = x.merge(
        m, on=["dataset", K, "peptide_sequence", "spectrum_id"], validate="many_to_one"
    )
    assert (
        len(x) == 9 * len(m)
        and not x.duplicated([K, "method"]).any()
        and x.common_evaluable.all()
        and x.candidate_set_verified.all()
        and x.truth_sites.astype(str).eq(x.true_position).all()
    )
    assert all(
        set(str(r.top_isoform_sets).split("|")) <= set(r.candidate_sites.split(";"))
        and r.true_position in r.candidate_sites.split(";")
        for r in x.itertuples()
    )
    x["unique_call"] = x.tie_count.eq(1)
    x["correct"] = x.unique_call & x.predicted_sites.astype(str).eq(x.true_position)
    x.method = x.method.replace({"MaxQuant": "Andromeda", "DeepMS2-phospho": "DeepMS2"})
    x.to_parquet(O / "baseline/original.parquet")
    rows = []
    best = {}
    for d, a in x[x.partition == "development"].groupby("dataset"):
        for name, g in a.groupby("method"):
            r = dict(
                dataset=d,
                method=name,
                accuracy=g.correct.mean(),
                n=len(g),
                clusters=g[C].nunique(),
            )
            for t in [0.05, 0.01]:
                r.update(
                    {k + str(round(100 * t)): v for k, v in calibrate(g, t).items()}
                )
            rows.append(r)
        best[d] = max(
            [r for r in rows if r["dataset"] == d],
            key=lambda r: (r["dev_n5"], r["dev_n1"], r["accuracy"]),
        )["method"]
    print(best)
    pd.DataFrame(rows).to_csv(O / "baseline/selection.csv", index=False)
    (O / "baseline/best.json").write_text(json.dumps(best))
    for (d, name), g in x.groupby(["dataset", "method"]):
        if name in [best[d], "DeepMS2", "DeepFLR", "DeepRescore2"]:
            f = Path(g.native_prediction_source.iloc[0]) / "candidate_scores.tsv"
            print(f, f.exists())
            if f.exists():
                snap(f, d + name + ".tsv")
P = next(M.glob("Figure4_Prelim*"))
E = O / "candidate_evidence"
V = O / "candidate_scores"
F = O / "flr_evaluation"
H = O / "stage4_confidence_estimation"
G = O / "stage3_decision_aware_utilization"
T = O / "stage1_complete_information"
L = O / "stage2_evidence_reliability"
K2 = [K, "site"]
from functools import lru_cache


@lru_cache(15)
def weights(k):
    rng = np.random.default_rng(20261210)
    return np.array(
        [np.bincount(i, minlength=k) for i in rng.integers(k, size=(2000, k))], float
    )


def cluster(g, values):
    ix, u = pd.factorize(g[C], sort=True)
    a = np.zeros((len(u), values.shape[1]))
    np.add.at(a, ix, values)
    return weights(len(u)) @ a


def ci(v):
    v = v[np.isfinite(v)]
    return np.quantile(v, [0.025, 0.975]) if len(v) >= 1900 else (np.nan, np.nan)


def parts(g):
    return [("Overall", g), *g.groupby("group")]


def selection():
    return json.loads((S / "selection.json").read_text())


def matched(n):
    return (
        "O" + n[-1] if n.startswith("D") else "FullE0" if n.startswith("Full") else "E0"
    )
