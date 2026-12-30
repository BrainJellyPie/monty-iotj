"""Random search of the filter constants in the design periods: python tune.py <trials> <seed>"""

from paths import CACHE
import sys, pickle, numpy as np, pandas as pd, json, time
from core import *

C, n, seed = CACHE, int(sys.argv[1]), int(sys.argv[2])
DS = pickle.load(open(C + "/design.pkl", "rb"))
rng = np.random.default_rng(seed)
dom = np.array([e["domain"] for e in DS])
dw = [pd.Timestamp(e["t0"]).dayofweek for e in DS]


def rm(P, X, D, M):
    e = (P - X[D:])[~M]
    return float(np.sqrt((e**2).mean()))


def one(c, o):
    r = []
    for e, d in zip(DS, dw):
        B = monty(e["X"], e["D"], dow=d, comm=c, **o)
        r.append(rm(B.mean(), e["X"], e["D"], B.M))
    return r


f = open(f"{C}/tune_{seed}.jsonl", "w")
for i in range(n):
    ch = lambda *a: a[rng.integers(len(a))]
    c = dict(
        ridge=ch(0.02, 0.05, 0.1, 0.15, 0.3, 0.6),
        shrink=ch(0.02, 0.05, 0.1, 0.2),
        eb=ch(0.0, 0.15, 0.3, 0.6, 1.0),
        hetero=ch(0.0, 0.5, 1.0),
        qinf=ch(0.7, 1.0, 1.4, 2.0),
        rho=ch(0.97, 0.985, 0.995),
    )
    if ch(0, 1):
        c["warps"] = WARPS
    o = dict(
        switch=False,
        huber=ch(1.5, 2.0, 2.5, 3.0, 4.0),
        tau=ch(8.0, 12.0, 18.0, 25.0, 40.0),
        memo=ch(0.8, 0.9, 0.95, 0.98, 0.99),
        sweeps=ch(1, 2, 3, 5),
    )
    try:
        r = one(c, o)
    except Exception as ex:
        print(ex)
        continue
    c["warps"] = "on" if "warps" in c else "off"
    f.write(json.dumps(dict(c=c, o=o, r=r)) + "\n")
    f.flush()
