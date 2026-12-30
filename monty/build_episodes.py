"""Periods of the design networks (design, pretrain) and of the test networks (test): python build_episodes.py <design|pretrain|test>
design.pkl serves to choose constants, design_sub.pkl is a part of it, and pretrain.pkl contains the training periods of the gating network.
"""

import sys, pickle, numpy as np, pandas as pd
from networks import *

part = sys.argv[1]
pm = pickle.load(open(C + "/pm_cities.pkl", "rb"))
lg = lambda X: np.log1p(X)
perm = np.random.default_rng(321).permutation(370)
E = electricity()
ea, eb = E.iloc[:, np.sort(perm[:185])], E.iloc[:, np.sort(perm[185:])]
P = lambda d: pd.DataFrame(d, index=["x", "y"]).T


def show(L):
    print(
        len(L),
        pd.Series([(e["domain"], e["net"]) for e in L]).value_counts().sort_index().to_string() if len(L) < 200 else "",
        "N",
        np.percentile([e["X"].shape[1] for e in L], [0, 50, 100]),
        flush=True,
    )


def design(ne_pm, ne_o, seed):
    out = []
    for i, (c, (sp, V, pos)) in enumerate(pm.items()):
        if sp == "design":
            out += make("PM2.5", c, "design", V, P(pos).loc[V.columns], ne_pm, seed + i, tf=lg, sdmin=0.15)
    V, pos = traffic("METR-LA")
    out += make("Traffic", "METR-LA", "design", V, pos, ne_o, seed + 100, contiguous=True, sdmin=0.5)
    out += make(
        "Load", "Clients A", "design", ea, None, ne_o, seed + 200, tf=load_factor(14), sdmin=0.02, start="2012-01-01"
    )
    F = freiburg()
    out += make("Temperature", "Freiburg", "design", F, None, ne_o, seed + 300, sdmin=0.5)
    return out


if part == "design":
    D = design(3, 8, 0)
    show(D)
    pickle.dump(D, open(C + "/design.pkl", "wb"))
    dom = np.array([e["domain"] for e in D])
    pickle.dump(
        [
            D[i]
            for d in ("PM2.5", "Traffic", "Load", "Temperature")
            for i in np.where(dom == d)[0][:: (5 if d == "PM2.5" else 3)]
        ],
        open(C + "/design_sub.pkl", "wb"),
    )
if part == "pretrain":
    D = design(26, 64, 5000)
    show(D)
    pickle.dump(
        [{k: (v.astype("float32") if k == "X" else v) for k, v in e.items()} for e in D],
        open(C + "/pretrain.pkl", "wb"),
    )
if part == "test":
    out = []
    for i, (c, (sp, V, pos)) in enumerate(pm.items()):
        if sp == "test":
            out += make("PM2.5", c, "test", V, P(pos).loc[V.columns], 2, 9000 + i, tf=lg, sdmin=0.15)
    V, pos = traffic("PEMS-BAY")
    out += make("Traffic", "PEMS-BAY", "test", V, pos, 8, 9100, contiguous=True, sdmin=0.5)
    out += make("Load", "Clients B", "test", eb, None, 8, 9200, tf=load_factor(14), sdmin=0.02, start="2012-01-01")
    for i, (n, (V, pos)) in enumerate(pickle.load(open(C + "/wow.pkl", "rb")).items()):
        out += make(
            "Temperature", "WOW " + n, "test", V, pos, 3 if i == 0 else 1, 9300 + i, sdmin=0.5, nmin=11, nmax=28
        )
    z = zipfile.ZipFile(C + "/novisad.zip")
    nm = [i for i in z.namelist() if i.endswith(".csv")][0]
    V = pd.read_csv(z.open(nm))
    V.index = pd.to_datetime(V.date + " " + V.time, format="%d.%m.%Y %H:%M")
    V = V.drop(columns=["date", "time"]).apply(pd.to_numeric, errors="coerce").astype("float32")
    out += make("Temperature", "Novi Sad", "test", V, None, 3, 9400, sdmin=0.5, nmin=11)
    H = hospital()
    H = H[~H.index.duplicated()].resample("h").mean()
    out += make("Hospital", "UMC Freiburg", "test", H.astype("float32"), None, 6, 9500, sdmin=0.1)
    show(out)
    pickle.dump(out, open(C + "/test.pkl", "wb"))
