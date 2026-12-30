"""The truncated Kalman filter with its own constants in all experiments: python run_truncated.py <worker> <workers>"""

from paths import CACHE
import sys, os, json, pickle, numpy as np, pandas as pd
from core import *
from run_conditions import rest_msg
from run_loss import known

w, W = int(sys.argv[1]), int(sys.argv[2])
Cc = CACHE
CFG = {r: json.load(open(f"{Cc}/truncated_constants_{r}.json")) for r in ("max", "rest")}
os.makedirs(Cc + "/truncated", exist_ok=True)
fo = open(f"{Cc}/truncated_conditions_{w}.jsonl", "w")


def tk(X, D, dow, msg, rule="rest", ok=None):
    q = CFG[rule]
    B = monty(
        X,
        D,
        dow=dow,
        msg=msg,
        k=msg[0].shape[1],
        ok=ok,
        comm={**q["c"], **({"warps": WARPS} if q["warps"] else {})},
        switch=False,
        huber=0.0,
        tau=0.0,
        sweeps=1,
    )
    return B.mean(), B


def sd(B):
    s = np.sqrt(B.v)
    v = [B.raw(B.m + q * s) for q in GH[0]]
    a = GH[1] / GH[1].sum()
    m = sum(k * x for k, x in zip(a, v))
    return np.sqrt(np.maximum(sum(k * (x - m) ** 2 for k, x in zip(a, v)), 1e-12))


def load(f):
    return list(enumerate(pickle.load(open(f"{Cc}/{f}.pkl", "rb"))))[w::W]


def un(e):
    return np.asarray(e["X"], float), e["D"], pd.Timestamp(e["t0"]).dayofweek


def put(mode, i, e, P, X, D, B, idx=None, **k):
    T = X[D:]
    c = np.ones(X.shape[1], bool) if idx is None else idx
    fo.write(
        json.dumps(
            dict(
                mode=mode,
                i=i,
                domain=e["domain"],
                net=e["net"],
                N=X.shape[1],
                m="Truncated Kalman",
                **k,
                all=float(np.sqrt(((P - T)[:, c] ** 2).mean())),
                ref=float(np.sqrt((((B.b - T) ** 2)[:, c]).mean())),
                mx=float(np.sqrt(((P[:, c].max(1) - T[:, c].max(1)) ** 2).mean())),
            )
        )
        + "\n"
    )
    fo.flush()


for i, e in load("test"):
    X, D, dow = un(e)
    D1 = int(round(D * 0.7 / 24)) * 24
    P, B = tk(X, D, dow, rest_msg(X, D))
    Pm, Bm = tk(X, D, dow, message(X, D), "max")
    o, B1 = tk(X[:D], D1, dow, rest_msg(X[:D], D1))
    r = (np.abs(X[D1:D] - o) / sd(B1))[~B1.M]
    np.savez_compressed(
        f"{Cc}/truncated/{i:03d}.npz",
        P=P.astype("f4"),
        sd=sd(B).astype("f4"),
        Pmax=Pm.astype("f4"),
        sdmax=sd(Bm).astype("f4"),
        k=float(np.clip(0.5 + 0.5 * np.quantile(r, 0.9) / 1.645, 0.7, 2.0)),
    )
for i, e in load("test_sub"):
    X, D, dow = un(e)
    T, N = X.shape
    for k in (1, 2, 3, 5):
        P, B = tk(X, D, dow, rest_msg(X, D, 2, k))
        put("cond", i, e, P, X, D, B, study="k", x=k)
    R0 = rest_msg(X, D)[0]
    for q in (0.1, 0.2, 0.3, 0.5):
        ok = np.ones(T, bool)
        ok[D:] = np.random.default_rng(1000 + i).random(T - D) > q
        P, B = tk(X, D, dow, known(X, R0, ok), ok=ok)
        put("cond", i, e, P, X, D, B, study="loss", x=q)
    for d in (3, 5, 7, 10):
        Y, Dd = X[D - d * 24 :], d * 24
        P, B = tk(Y, Dd, (dow + 14 - d) % 7, rest_msg(Y, Dd))
        put("cond", i, e, P, Y, Dd, B, study="days", x=d)
    for kind in ("high", "low", "stuck"):
        for q in (0, 1, 2, 4):
            if kind != "high" and q == 0:
                continue
            rng = np.random.default_rng(2000 + i)
            Y = X.copy()
            bad = rng.permutation(N)[:q]
            lift = 2.5 * X[:D].std(0).mean()
            good = np.ones(N, bool)
            good[bad] = False
            for b_ in bad:
                a = D + int(rng.integers(0, (T - D) // 2))
                if kind == "stuck":
                    Y[a:, b_] = Y[a, b_]
                else:
                    Y[a:, b_] += lift if kind == "high" else -lift
            for h in ((2, 6) if kind == "high" else (2,)):
                P, B = tk(Y, D, dow, rest_msg(Y, D, h))
                put("fault", i, e, P, Y, D, B, good, study=kind, x=q, h=h)
    for kind, q in (
        [("none", 0.0)] + [("hour", a) for a in (0.05, 0.1, 0.2, 0.3)] + [("day", a) for a in (0.05, 0.1, 0.2, 0.3)]
    ):
        rng = np.random.default_rng(3000 + i)
        H = np.ones((T, N), bool)
        if kind == "hour":
            H[D:] = rng.random((T - D, N)) >= q
        if kind == "day":
            H[D:] = ~np.repeat(rng.random(((T - D) // 24, N)) < q, 24, 0)
        R = np.zeros((T, 1), int)
        hi = np.full((T, N), np.inf)
        last = np.full(N, -99)
        for t in range(T):
            r = t - last <= 2
            j = int(np.argmax(np.where(r | ~H[t], -np.inf, X[t])))
            R[t, 0] = j
            hi[t] = np.where(r, np.inf, X[t, j])
            last[j] = t
        P, B = tk(X, D, dow, (R, np.full((T, N), -np.inf), hi))
        put("heard", i, e, P, X, D, B, study=kind, x=q)
    print("sub", i, flush=True)
for i, e in load("test_size"):
    X, D, dow = un(e)
    o = np.random.default_rng(3000 + i).permutation(X.shape[1])
    for n in (10, 20, 40, 80, 160):
        if n > X.shape[1]:
            break
        Z = X[:, o[:n]]
        h = max(2, round(n / 15))
        P, B = tk(Z, D, dow, rest_msg(Z, D, h))
        put("size", i, e, P, Z, D, B, n=n, h=h)
        if n >= 20:
            P, B = tk(Z, D, dow, rest_msg(Z, D, 2, n // 20))
            put("grow", i, e, P, Z, D, B, n=n, k=n // 20)
for i, e in load("test_long"):
    X, D, dow = un(e)
    P, B = tk(X, D, dow, rest_msg(X, D))
    T = X[D:]
    for a in range(0, len(T) - 1, 720):
        s = slice(a, a + 720)
        fo.write(
            json.dumps(
                dict(
                    mode="long",
                    i=i,
                    domain=e["domain"],
                    net=e["net"],
                    N=X.shape[1],
                    m="Truncated Kalman",
                    month=a // 720 + 1,
                    all=float(np.sqrt(((P[s] - T[s]) ** 2).mean())),
                    ref=float(np.sqrt(((B.b[s] - T[s]) ** 2).mean())),
                )
            )
            + "\n"
        )
    print("long", i, flush=True)
fo.close()
