"""Best resting time against the number of sensors in nested subsets of design networks: python tune_rest_by_size.py <worker> <workers>"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from networks import *
from conditions_lib import *

w, W = int(sys.argv[1]), int(sys.argv[2])
f = open(f"{C}/rest_by_size_{w}.jsonl", "w")
pm = pickle.load(open(C + "/pm_cities.pkl", "rb"))
P = lambda d: pd.DataFrame(d, index=["x", "y"]).T
S = []
for c, n, m in (("Brussels", 4, 160), ("Leuven", 2, 80)):
    _, V, pos = pm[c]
    S += make(
        "PM2.5", c, "design", V, P(pos).loc[V.columns], n, 777, nmin=m, nmax=m, tf=np.log1p, sdmin=0.15, tries=1500
    )
print([(e["net"], e["X"].shape) for e in S], flush=True)
for i, e in list(enumerate(S))[w::W]:
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    o = np.random.default_rng(3000 + i).permutation(X.shape[1])
    for n in (10, 20, 40, 80, 160):
        if n > X.shape[1]:
            break
        Z = X[:, o[:n]]
        t = time.time()
        for h in ([1, 2, 3, 4, 6, 8, 12, 16, 24, 32] if n > 20 else [1, 2, 3, 4, 6, 8]):
            P, B = steady(Z, D, dow, True, msg=message(Z, D, "rest", hold=h))
            f.write(json.dumps(dict(i=i, net=e["net"], n=n, h=h, m="steady", **met(P, B, Z, D))) + "\n")
        for q in ("steady", "trusting", "wary"):
            k = BANK[q]
            B = monty(Z, D, rule="robin", dow=dow, comm=k["c"], trunc=False, **k["o"])
            P = np.where(B.M, B.xr, B.raw(B.m))
            f.write(json.dumps(dict(i=i, net=e["net"], n=n, h=0, m="robin " + q, **met(P, B, Z, D))) + "\n")
        f.flush()
        print(i, e["net"], n, round(time.time() - t, 1), flush=True)
