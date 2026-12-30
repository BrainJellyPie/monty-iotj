"""How often each rule names one of the highest sensors, and how long a new highest sensor waits for its report: python run_peaks.py"""

import sys, os, pickle, numpy as np, pandas as pd
from run_choice import *
from run_choice import _ep
from run_conditions import rest_msg

E = pickle.load(open(Cc + "/test.pkl", "rb"))
R = []


def tod_named(X, D, dow):
    import run_choice as rc

    keep = []
    f = np.argmax

    class A:  # record the sensor that the rule names
        def __getattr__(s, n):
            return getattr(np, n)

        def argmax(s, a, *k):
            j = f(a, *k)
            keep.append(int(j))
            return j

    old = rc.np
    rc.np = A()
    try:
        P = rc.largest_error(X, D, dow)
    finally:
        rc.np = old
    return np.array(keep)


for i, e in enumerate(E):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    T = X[D:]
    L, N = T.shape
    rk = (-T).argsort(1, kind="stable").argsort(1)
    top = T.argmax(1)
    J = {
        "max": X.argmax(1)[D:],
        "rest2": rest_msg(X, D)[0][D:, 0],
        "rest2 exc 0.5": rest_exc(X, D, 2, 0.5)[0][D:, 0],
        "round robin": np.arange(L) % N,
        "odd rest2": rest_exc(X, D, 2, None, "odd")[0][D:, 0],
        "largest error": tod_named(X, D, dow),
    }
    for n, j in J.items():
        assert len(j) == L, (n, len(j), L)
        r = rk[np.arange(L), j]
        new = np.where(np.r_[True, top[1:] != top[:-1]])[0]
        w = []
        for a in new:  # hours until the new highest sensor is named, counted while it stays the highest
            b = a
            while b < L and top[b] == top[a]:
                b += 1
            q = np.where(j[a:b] == top[a])[0]
            w.append((q[0] if len(q) else b - a, len(q) > 0, b - a))
        w = np.array(w)
        lg = w[:, 2] >= 3
        R.append(
            dict(
                i=i,
                domain=e["domain"],
                net=e["net"],
                m=n,
                first=(r == 0).mean(),
                three=(r <= 2).mean(),
                five=(r <= 4).mean(),
                wait=w[lg, 0].mean() if lg.any() else np.nan,
                named=w[lg, 1].mean() if lg.any() else np.nan,
            )
        )
R = pd.DataFrame(R)
R.to_csv(Cc + "/peaks.csv", index=False)
print(R.groupby(["m", "domain"])[["first", "three", "five", "wait", "named"]].mean().groupby("m").mean().round(3))
