"""Classical methods under other operating conditions and with faulty sensors, and the single filter without its parts, with the messages of the resting rule:
python run_conditions.py <cond|fault|parts> <worker> <workers>"""

import sys, os, json, pickle, time, copy, numpy as np, pandas as pd, torch
from conditions_lib import *

if __name__ == "__main__":
    mode, w, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    fo = open(f"{Cc}/compared_{mode}_{w}.jsonl", "w")
    E = pickle.load(open(Cc + ("/test.pkl" if mode == "parts" else "/test_sub.pkl"), "rb"))


def put(**k):
    fo.write(json.dumps({a: (float(b) if isinstance(b, (np.floating, float)) else b) for a, b in k.items()}) + "\n")
    fo.flush()


def rest_msg(X, D, h=2, k=1, ok=None):
    """the k highest sensors among those that do not rest; each of them then rests for h hours"""
    T, N = X.shape
    R = np.zeros((T, k), int)
    lo = np.full((T, N), -np.inf)
    hi = np.full((T, N), np.inf)
    last = np.full(N, -(10**6))
    for t in range(T):
        r = t - last <= h
        r = r if r.sum() < N - k else np.zeros(N, bool)
        j = np.argsort(-np.where(r, -np.inf, X[t]), kind="stable")[:k]
        R[t] = j
        hi[t] = np.where(r, np.inf, X[t, j[-1]])
        last[j] = t
    if ok is not None:
        hi[~ok] = np.inf
    return R, lo, hi


def base(X, D, dow, msg, ok=None):
    """truncated and robust Kalman filter and extremely randomized trees on the same messages"""
    ok = np.ones(len(X), bool) if ok is None else ok
    k = msg[0].shape[1]
    o = {}
    P, B = steady(X, D, dow, True, msg=msg, k=k, ok=ok, huber=0.0, tau=0.0, sweeps=1)
    o["Truncated Kalman"] = P, B
    P, B = steady(X, D, dow, False, msg=msg, k=k, ok=ok)
    o["Robust Kalman"] = B.fix(P), B
    b, s = frame(X, D, dow, S_["c"])
    o["Extra Trees"] = B.fix(b[D:] + s[D:] * recall(X, D, D, msg[0], ok, dow, b, s, 200)), B
    return o


for i in (range(w, len(E), W) if __name__ == "__main__" else []):
    e = E[i]
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    N = X.shape[1]
    T = len(X)
    b0 = dict(i=i, domain=e["domain"], net=e["net"], N=N)
    t = time.time()
    if mode == "cond":
        for k in (1, 2, 3, 5):
            m = rest_msg(X, D, 2, k)
            for n, (P, B) in base(X, D, dow, m).items():
                put(study="k", x=k, m=n, **b0, **met(P, B, X, D))
        for q in (0.1, 0.2, 0.3, 0.5):
            ok = np.ones(T, bool)
            ok[D:] = np.random.default_rng(1000 + i).random(T - D) > q
            m = rest_msg(X, D, 2, 1, ok)
            for n, (P, B) in base(X, D, dow, m, ok).items():
                put(study="loss", x=q, m=n, **b0, **met(P, B, X, D))
        for d in (3, 5, 7, 10):
            Y, Dd, dd = X[D - d * 24 :], d * 24, (dow + 14 - d) % 7
            m = rest_msg(Y, Dd)
            for n, (P, B) in base(Y, Dd, dd, m).items():
                put(study="days", x=d, m=n, **b0, **met(P, B, Y, Dd))
    if mode == "fault":
        for q in (0, 1, 2, 4):
            rng = np.random.default_rng(2000 + i)
            Y = X.copy()
            bad = rng.permutation(N)[:q]
            lift = 2.5 * X[:D].std(0).mean()
            good = np.ones(N, bool)
            good[bad] = False
            for b_ in bad:
                Y[D + int(rng.integers(0, (T - D) // 2)) :, b_] += lift
            for h in (2, 6):
                m = rest_msg(Y, D, h)
                for n, (P, B) in base(Y, D, dow, m).items():
                    put(study="fault", x=q, h=h, m=n, **b0, **met(P, B, Y, D, good))
    if mode == "parts":  # single filter without one of its parts
        m = message(X, D, "rest")
        rec = lambda v, P: put(v=v, **b0, **met(P, B, X, D))
        for n, (c, a) in {
            "filter": ({}, {}),
            "filter, no silence": ({}, dict(trunc=False)),
            "filter, no link": ({}, dict(temporal=False)),
            "filter, no limits": ({}, dict(huber=0.0, tau=0.0)),
            "filter, no weekend": (dict(weekend=False), {}),
            "filter, no hourly scale": (dict(hetero=0.0), {}),
            "filter, no transform": (dict(warps=FLAT), {}),
            "filter, no residual": ({}, dict(p_stay=0.0)),
            "filter, one pass": ({}, dict(sweeps=1)),
            "filter, no shrinkage": (dict(eb=0.0), {}),
        }.items():
            B = monty(X, D, dow=dow, msg=m, comm={**S_["c"], **c}, **{**S_["o"], **a})
            rec(n, B.mean() if n != "filter, no silence" else np.where(B.M, B.xr, B.raw(B.m)))
    print(i, e["net"], round(time.time() - t, 1), flush=True)
