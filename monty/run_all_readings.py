"""Quantized readings of all sensors in one message, and messages of principal components or of the network mean, read by single filters: python run_all_readings.py"""

from paths import CACHE
import pickle, numpy as np, pandas as pd
from core import *
from gating import BANK
import length_lib
from run_mean import linear

length_lib.B_ = {"c": BANK["trusting"]["c"]}
E, S = (pickle.load(open(f"{CACHE}/{f}.pkl", "rb")) for f in ("test", "test_sub"))


def unpack(e):
    D = e["D"]
    return np.asarray(e["X"], float), D, pd.Timestamp(e["t0"]).dayofweek, int(round(D * 0.7 / 24)) * 24


def quantized(E, cfgs, name):
    out = []
    for i, e in enumerate(E):
        X, D, dow, D1 = unpack(e)
        T = X[D:]
        for b, ev in cfgs:
            P, base = length_lib.vector(X, D, dow, b, ev, b < 8)
            Q, _ = length_lib.vector(X[:D], D1, dow, b, ev, b < 8)
            off = (X[D1:D].max(1) - Q.max(1)).mean()
            er = P.max(1) - T.max(1)
            ref = np.sqrt(((base - T) ** 2).mean())
            out.append(
                dict(
                    i=i,
                    domain=e["domain"],
                    bank="trusting",
                    b=b,
                    ev=ev,
                    N=X.shape[1],
                    rel=np.sqrt(((P - T) ** 2).mean()) / ref,
                    mr=np.sqrt(((er + off * (np.abs(er) > 1e-9)) ** 2).mean()) / ref,
                )
            )
        print(name, i, flush=True)
    pd.DataFrame(out).to_csv(f"{CACHE}/all_readings_{name}.csv", index=False)


def summary(E, methods, name):
    out = []
    for i, e in enumerate(E):
        X, D, dow, D1 = unpack(e)
        T = X[D:]
        for (m, k), f in methods.items():
            P, base = f(X, D, dow)
            Q, _ = f(X[:D], D1, dow)
            off = (X[D1:D].max(1) - Q.max(1)).mean()
            er = P.max(1) - T.max(1)
            out.append(
                dict(
                    i=i,
                    domain=e["domain"],
                    net=e["net"],
                    N=X.shape[1],
                    m=m,
                    k=k,
                    bits=8 * k,
                    every=1,
                    all=np.sqrt(((P - T) ** 2).mean()),
                    ref=np.sqrt(((base - T) ** 2).mean()),
                    mx=np.sqrt((er**2).mean()),
                    mxc=np.sqrt(((er + off) ** 2).mean()),
                    hit=(P.argmax(1) == T.argmax(1)).mean(),
                    three=np.nan,
                )
            )
    pd.DataFrame(out).to_csv(f"{CACHE}/{name}.csv", index=False)


parts = lambda k: lambda X, D, dow: length_lib.parts(X, D, dow, k, 2**20)
quantized(E, [(8, 2), (8, 3), (8, 4), (8, 6)], "test")
quantized(S, [(b, ev) for b in (1, 2, 3, 4, 8) for ev in (1, 2, 3, 4, 6) if (b, ev) != (8, 1)], "sub")
summary(
    E,
    {
        ("mean | single", 1): lambda X, D, dow: linear(X, D, dow, "mean", huber=0.0),
        ("component | single", 1): lambda X, D, dow: linear(X, D, dow, "pc", huber=0.0),
    },
    "summary_values",
)
summary(S, {("components", k): parts(k) for k in (1, 2, 3, 4)}, "components_sub")
summary(E, {("components 2 | single", 2): parts(2)}, "components_test")
