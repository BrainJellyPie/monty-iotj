"""Gating networks with fewer estimators, without training periods of power that overlap the test periods, and wider neural networks: python run_variants.py"""

import os, json, pickle, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble

torch.set_num_threads(1)
fo = open(Cc + "/variants_0.jsonl", "w")


def keep(e, ke):
    f = e["f"].copy()
    f[..., [a for a in range(6) if a not in ke]] = 0
    return {**e, "f": f, "P": e["P"][..., ke]}


N_ = {n: nets_of(n, (0,)) for n in ("keep04", "keep0123", "keep0", "time")}
ref_ = nets_of("main", (0,))
wide = [t for t in ("iTransformer128s0", "GRIN48s0") if os.path.exists(f"{Cc}/neural_wide/076_{t}.npz")]
for i, e in enumerate(pickle.load(open(Cc + "/test.pkl", "rb"))):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    T = X[D:]
    f, M = F3(X, D, dow)
    ref = np.sqrt(((M.b - T) ** 2).mean())
    R = {"one gating network": ensemble(ref_, f, M)[0]}
    for n, k in N_.items():
        if k:
            R[n] = ensemble(k, f if n == "time" else keep(f, [int(a) for a in n[4:]]), M)[0]
    for t in wide:
        z = np.load(f"{Cc}/neural_wide/{i:03d}_{t}.npz")
        R[t] = z["P"].astype(float)
        R[t + " other"] = z["P0"].astype(float)
    for n, P in R.items():
        fo.write(
            json.dumps(
                dict(
                    i=i,
                    domain=e["domain"],
                    net=e["net"],
                    v=n,
                    all=float(np.sqrt(((P - T) ** 2).mean())),
                    ref=float(ref),
                )
            )
            + "\n"
        )
fo.close()
print("done")
