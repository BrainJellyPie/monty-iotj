"""Round robin with a single filter in nested networks: python run_robin_size.py <worker> <workers>"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from conditions_lib import *

w, W = int(sys.argv[1]), int(sys.argv[2])
hours = lambda n: max(2, round(n / 15))
E = pickle.load(open(Cc + "/test_size.pkl", "rb"))
fo = open(f"{Cc}/robin_size_{w}.jsonl", "w")
for i, e in list(enumerate(E))[w::W]:
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    o = np.random.default_rng(3000 + i).permutation(X.shape[1])
    for n in (10, 20, 40, 80, 160):
        if n > X.shape[1]:
            break
        Z = X[:, o[:n]]
        for q in ("steady", "trusting"):
            k = BANK[q]
            B = monty(Z, D, rule="robin", dow=dow, comm=k["c"], trunc=False, **k["o"])
            fo.write(
                json.dumps(
                    dict(
                        i=i,
                        net=e["net"],
                        n=n,
                        h=hours(n),
                        m="robin " + q,
                        **met(np.where(B.M, B.xr, B.raw(B.m)), B, Z, D),
                    )
                )
                + "\n"
            )
        fo.flush()
        print(i, e["net"], n, flush=True)
