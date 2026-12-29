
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

from phosloc.integration_base import *
import sys, re, ast, functools
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from phosloc.integration_common import *
from adapters.deepflr.benchmark import candidate_decoration
from adapters.deepflr.common import ION_SCHEMA
from phosloc.predicted_spectrum_schema import (
    decoration_to_deepms2_modification,
    decoration_to_pdeep3_modinfo,
    deepflr_matrix_to_ion_number_vectors,
    fragment_is_theoretically_valid,
    parse_channel,
    theoretical_mz_for_channel,
)
ms = "b1 b2 bn1 bn2 bo1 bo2 y1 y2 yn1 yn2 yo1 yo2".split()
pd3 = "b1 b2 y1 y2 bp1 bp2 yp1 yp2".split()
mapping = dict(
    zip(
        [
            "b+1",
            "b+2",
            "y+1",
            "y+2",
            "b+1-ModLoss",
            "b+2-ModLoss",
            "y+1-ModLoss",
            "y+2-ModLoss",
        ],
        pd3,
    )
)
layers = ["ms", "nl", "bud", "joint", "support", "redistribution", "p3", "flr"]
out = []
coverage = []
edges = []


@functools.lru_cache(1024)
def channels(seq, s, ox):
    dec = candidate_decoration(seq, s, ox)
    mass = []
    idx = []
    ch = []
    for c in ION_SCHEMA:
        meta1 = parse_channel(c)
        for i in range(1, len(seq)):
            if fragment_is_theoretically_valid(
                seq, dec, c[0], i, meta1["neutral_loss"]
            ):
                mass.append(theoretical_mz_for_channel(seq, dec, c, i))
                idx.append(i - 1)
                ch.append(c)
    return np.array(mass), np.array(idx), np.array(ch)


def build(seq, s, ox, raw, kind):
    masses, ind, ch = channels(seq, s, ox)
    keys = {"ms": ms + ["bp1", "bp2", "yp1", "yp2"], "p3": pd3, "flr": ION_SCHEMA}[kind]
    keep = np.isin(ch, keys)
    m = masses[keep]
    h = ch[keep]
    ij = ind[keep]
    v = np.array([raw[c][i] if c in raw else 0 for c, i in zip(h, ij)])
    assert np.isfinite(v).all() and v.min() >= 0
    if kind != "ms":
        return m, h, ij, v[:, None], len(v), int((v == 0).sum())
    ph = np.isin(h, ["bp1", "bp2", "yp1", "yp2"])
    bb = np.isin(h, ["b1", "b2", "y1", "y2"])
    nl = v.copy()
    valid = seq[int(s) - 1] in "ST"
    if valid:
        for i in np.flatnonzero(ph):
            b = h[i][0] + h[i][-1]
            nl[i] = raw[b][ij[i]] * 0.5
            nl[(h == b) & (ij == ij[i])] *= 0.5

    def bud(a, fill, adjust):
        return np.where(
            a > 0,
            0.9 * a + 0.1 * a.max() if adjust else a,
            np.where(fill, 0.1 * a.max(), 0),
        )

    fill = bb | (ph & valid)
    V = np.c_[
        v,
        nl,
        bud(v, bb, True),
        bud(nl, fill, True),
        bud(nl, fill, False),
        bud(nl, False, True),
    ]
    assert (
        np.allclose(v.sum(), nl.sum())
        and np.array_equal(V[:, 3] > 0, V[:, 4] > 0)
        and np.array_equal(V[:, 1] > 0, V[:, 5] > 0)
    )
    return m, h, ij, V, int((~ph).sum()), int(((v == 0) & ~ph).sum())


payload = pickle.load((S / "payload.pkl").open("rb"))
data = pd.read_csv(S / "partitions.csv", dtype={"candidate_sites": str})
print("loaded")
for d, g in data.groupby("dataset"):
    dm = {}
    p3 = {}
    fl = np.load(S / (d + "candidate_spectra.npz"), allow_pickle=True)["prediction"]
    man = pd.read_csv(S / (d + "candidate_manifest.tsv"), sep="\t", dtype=str)
    lookup = dict(zip(zip(man.psm_id, man.candidate_sites), range(len(man))))
    for f in sorted(S.glob(d + "*ions.json")):
        charge = int(f.name.split("charge")[1].split(".")[0])
        for rec in json.loads(f.read_text()):
            dm[rec["peptide"], rec.get("modification") or "", charge] = rec["ions"]
    for line in (S / (d + ".txt")).open():
        line = line.strip()
        if line.startswith("TITLE="):
            key = line[6:]
            p3[key] = {}
        elif "=" in line:
            a, b = line.split("=", 1)
            if a in mapping:
                c = mapping[a]
                vals = [max(0, float(i or 0)) for i in b.split(",")]
                p3[key][c] = vals[::-1] if c.startswith("y") else vals
    print(d, len(dm), len(p3))
    cache = {}
    for it, r in enumerate(g.itertuples()):
        pid = r.psm_id
        seq = r.peptide_sequence
        sites = r.candidate_sites.split(";")
        ox = ";".join(str(t["position"]) for t in json.loads(r.other_modifications))
        q = payload[pid]["query"]
        charge = int(payload[pid]["charge"])
        order = q[:, 0].argsort()
        x = q[order, 0]
        y = np.sqrt(q[order, 1] / q[:, 1].max())
        k = len(sites)
        features = [{K: pid, "site": s} for s in sites]
        for kind, labels in [("ms", layers[:6]), ("p3", ["p3"]), ("flr", ["flr"])]:
            records = []
            counts = []
            for s in sites:
                dec = candidate_decoration(seq, s, ox)
                raw = None
                if kind == "ms":
                    raw = dm.get(
                        (seq, decoration_to_deepms2_modification(seq, dec), charge)
                    )
                elif kind == "p3":
                    raw = p3.get(
                        f"{seq}|{decoration_to_pdeep3_modinfo(seq, dec)}|{charge}"
                    )
                elif (pid, s) in lookup:
                    raw = deepflr_matrix_to_ion_number_vectors(
                        np.exp2(fl[lookup[pid, s]]) - 1
                    )
                keys = {"ms": ms, "p3": pd3, "flr": ION_SCHEMA}[kind]
                missing = ",".join(
                    c
                    for c in keys
                    if raw is not None and (c not in raw or len(raw[c]) < len(seq) - 1)
                )
                ok = raw is not None and not missing
                counts.append(ok)
                coverage.append([pid, s, kind, raw is not None, missing, ok])
                records.append(raw)
            if not all(counts):
                continue
            V = np.zeros((len(x), k, len(labels)))
            total = np.zeros((k, len(labels)))
            for i, (s, raw) in enumerate(zip(sites, records)):
                key = (kind, seq, s, charge, ox)
                if kind != "flr" and key in cache:
                    z = cache[key]
                else:
                    z = build(seq, s, ox, raw, kind)
                    if kind != "flr" and len(cache) < 15000:
                        cache[key] = z
                m, h, ij, v, eligible, zeros = z
                total[i] = v.sum(0)
                features[i][kind + "_eligible"] = eligible
                features[i][kind + "_zero"] = zeros
                left = x.searchsorted(m - 0.02)
                right = x.searchsorted(m + 0.02, "right")
                jj = np.repeat(np.arange(len(m)), right - left)
                pp = (
                    np.repeat(left, right - left)
                    + np.arange(len(jj))
                    - np.repeat(np.cumsum(right - left) - (right - left), right - left)
                )
                np.maximum.at(V[:, i], pp, v[jj])
                for l, name in enumerate(labels):
                    features[i][name + "_represented"] = len(
                        np.unique(m[v[:, l] > 0].round(6))
                    )
            hit = np.flatnonzero(V.any((1, 2)))
            V = V[hit]
            w = y[hit, None, None]
            support = V > 0
            common = support.all(1, keepdims=True)
            spec = 1 - support.mean(1, keepdims=True)
            root = np.sqrt(V)
            den = np.sqrt(np.maximum(1e-16, total * y.dot(y)))
            cos = (root * w).sum(0) / den
            shared = (root * w * common).sum(0) / den
            diag = (support * w * spec).sum(0)
            agree = (root * w * spec).sum(0) / den
            for i in range(k):
                for l, name in enumerate(labels):
                    for code, values in [
                        ("cos", cos),
                        ("shared", shared),
                        ("diag", diag),
                        ("agree", agree),
                    ]:
                        features[i]["B_" + name + "_" + code] = values[i, l]
                    if kind == "ms":
                        features[i][name + "_activation"] = int(
                            (support[:, i, l] & ~support[:, i, 0]).sum()
                        )
                for j in np.flatnonzero(support[:, i].any(1)):
                    edges.append(
                        (
                            pid,
                            sites[i],
                            int(order[hit[j]]),
                            kind,
                            *V[j, i],
                            *([None] * (6 - len(labels))),
                        )
                    )
        out.extend(features)
        if it % 2000 == 0:
            print(d, it)
    pd.DataFrame(
        edges, columns=K2 + ["peak_id", "predictor", "raw"] + layers[1:6]
    ).to_parquet(E / (d + "_prediction_peaks.parquet"), index=False, compression="zstd")
    edges = []
pd.DataFrame(out).to_parquet(E / "prediction.parquet", index=False)
pd.DataFrame(
    coverage, columns=K2 + ["source", "record", "missing_channels", "valid"]
).to_parquet(E / "coverage.parquet", index=False)
