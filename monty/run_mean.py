"""One number per hour that describes all sensors at once: the network mean or the score of the first principal component."""

from paths import CACHE
import os, sys, pickle, json, numpy as np, pandas as pd
from core import *

C_ = CACHE + "/"


def linear(X, D, dow, kind, ridge=0.1, shrink=0.1, huber=2.5, hetero=0.5):
    p = commission(X[:D], dow, ridge=ridge, shrink=shrink, hetero=hetero)
    T, N = X.shape
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = (X - b) / s - p["mz"]
    if kind == "mean":
        w = np.ones(N) / N
    else:
        w = np.linalg.eigh(np.cov((X[:D] - b[:D]).T))[1][:, -1]
        w = w * np.sign(w.sum())
    m, P = p["z0"].copy(), p["Q"] * 0.5
    Phi, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    for t in range(D, T):
        m = Phi @ m
        P = Phi @ P @ Phi.T + Q
        a = w * s[t]
        y = a @ Z[t]
        c = P @ a
        v = a @ c
        e = y - a @ m
        g = min(1.0, huber / max(abs(e) / np.sqrt(v), 1e-9)) if huber else 1.0
        m = m + g * c / v * e
        P = P - g * np.outer(c, c) / (v * 1.0001)
        out[t - D] = b[t] + s[t] * (m + p["mz"])
    return out, b[D:]


if __name__ == "__main__":
    R = []
    for part in ("design_", "test"):
        E = pickle.load(open(C_ + ("design_sub.pkl" if part == "design_" else "test.pkl"), "rb"))
        for i, e in enumerate(E):
            X, D = np.asarray(e["X"], float), e["D"]
            dow = pd.Timestamp(e["t0"]).dayofweek
            T = X[D:]
            for kind in ("mean", "pc"):
                for hb in (0.0, 2.5):
                    P, b = linear(X, D, dow, kind, huber=hb)
                    r = np.sqrt(((b - T) ** 2).mean())
                    R.append(
                        dict(
                            part=part,
                            i=i,
                            domain=e["domain"],
                            net=e["net"],
                            kind=kind,
                            huber=hb,
                            rel=np.sqrt(((P - T) ** 2).mean()) / r,
                            mx=np.sqrt(((P.max(1) - T.max(1)) ** 2).mean()) / r,
                        )
                    )
    pd.DataFrame(R).to_csv(C_ + "summaries.csv", index=False)
