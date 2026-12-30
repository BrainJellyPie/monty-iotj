"""The factor that adapts the interval width, determined for the compared filters as for MONTY: python run_cover.py"""

from paths import CACHE
import os, json, pickle, numpy as np, pandas as pd
from run_compared import classic_msg
from run_conditions import rest_msg

Cc = CACHE
R = {}
for i, e in enumerate(pickle.load(open(Cc + "/test.pkl", "rb"))):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    D1 = int(round(D * 0.7 / 24)) * 24
    o, B = classic_msg(X[:D], D1, dow, rest_msg(X[:D], D1))
    u = ~B.M
    R[i] = {
        n: float(
            np.clip(
                0.5 + 0.5 * np.quantile((np.abs(X[D1:D] - B.fix(o[n])) / np.maximum(s, 1e-9))[u], 0.9) / 1.645, 0.7, 2.0
            )
        )
        for n, s in B.sdv.items()
    }
json.dump(R, open(Cc + "/interval_factors.json", "w"))
print(pd.DataFrame(R).T.describe().round(2))
