"""Further choices of the reported sensor, read by the balanced filter: python run_choice.py <design|test>"""

from paths import CACHE, FILTERS
import sys, os, pickle, numpy as np, pandas as pd
from core import *
from core import _rank1, _ep
import json

B_ = json.load(open(FILTERS))["steady"]
B_["c"]["warps"] = WARPS
Cc = CACHE


def rest_exc(X, D, h=2, delta=None, base="max"):
    """highest of the sensors that do not rest; with delta, a resting sensor may report again once it exceeds its last report by delta standard deviations of its commissioning phase, which bounds the resting sensors as well"""
    T, N = X.shape
    mu, sd = X[:D].mean(0), X[:D].std(0) + 1e-6
    R = np.zeros((T, 1), int)
    lo = np.full((T, N), -np.inf)
    hi = np.full((T, N), np.inf)
    last = np.full(N, -(10**6))
    lr = np.full(N, np.inf)
    for t in range(T):
        r = t - last <= h
        if r.sum() >= N - 1:
            r = np.zeros(N, bool)
        lim = np.where(r, lr + (np.inf if delta is None else delta * sd), -np.inf)
        c = X[t] > lim
        if base == "max":
            j = np.argmax(np.where(c, X[t], -np.inf))
            hi[t] = np.where(r, np.maximum(lim, X[t, j]), X[t, j])
        else:
            d = np.abs((X[t] - mu) / sd)
            j = np.argmax(np.where(c, d, -np.inf))
            hi[t] = np.where(c, mu + d[j] * sd, np.inf)
            lo[t] = np.where(c, mu - d[j] * sd, -np.inf)
        R[t, 0] = j
        last[j] = t
        lr[j] = X[t, j]
    return R, lo, hi


def largest_error(X, D, dow, two=True, h=0):
    """the gateway applies the filter of the receiver and names the sensor with the largest prediction error"""
    p = commission(X[:D], dow, **B_["c"])
    T, N = X.shape
    hh, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, hh]
    s = p["s"][hh]
    g = lambda x, t: warp((x - b[t]) / s[t], p["a"]) - p["mz"]
    raw = lambda z, t: b[t] + s[t] * unwarp(z + p["mz"], p["a"])
    m, P = p["z0"].copy(), p["Q"] * 0.5
    Phi, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    exc = np.zeros(N)
    rp = np.ones(N)
    last = np.full(N, -99)
    for t in range(D, T):
        m = Phi @ m
        P = np.ascontiguousarray(Phi @ P @ Phi.T + Q)
        exc *= 0.8
        xp = raw(m + exc, t)
        e = np.abs(X[t] - xp)
        r = t - last <= h if h else np.zeros(N, bool)
        j = int(np.argmax(np.where(r, -1, e)))
        last[j] = t
        lo, hi = np.where(r, -np.inf, xp - e[j]), np.where(r, np.inf, xp + e[j])
        LO = np.where(np.isfinite(lo), g(np.where(np.isfinite(lo), lo, 0), t), -1e18)
        HI = np.where(np.isfinite(hi), g(np.where(np.isfinite(hi), hi, 0), t), 1e18)
        y = g(X[t], t)[j]
        v = P[j, j]
        z = (y - m[j]) / np.sqrt(v)
        ga = min(1.0, 2.5 / max(abs(z), 1e-9))
        rp[j] = 0.9 * rp[j] + 0.1 * min(z * z, 100.0)
        ga *= min(1.0, (12.0 / rp[j]) ** 2)
        c = P[:, j].copy()
        m = m + ga * c / v * (y - m[j])
        P = P - ga * 0.9999 * np.outer(c, c) / v
        skip = np.zeros(N, bool)
        skip[j] = True
        if two:
            _ep(m, P, N, False, LO, HI, skip, 3)
        exc[j] = y - m[j]
        q = np.clip(raw(m + exc, t), lo, hi)
        q[j] = X[t, j]
        out[t - D] = q
        P = (P + P.T) / 2
    return out


if __name__ == "__main__":
    E = pickle.load(open(Cc + ("/design_sub.pkl" if sys.argv[1] == "design" else "/test.pkl"), "rb"))
    R = []
    for i, e in enumerate(E):
        X, D = np.asarray(e["X"], float), e["D"]
        dow = pd.Timestamp(e["t0"]).dayofweek
        T = X[D:]
        Z = {}
        for n, m in {
            "rest2": rest_exc(X, D),
            "max": message(X, D),
            **{f"rest2 exc {d}": rest_exc(X, D, 2, d) for d in (0.0, 0.25, 0.5, 1.0)},
            "rest3 exc 0.5": rest_exc(X, D, 3, 0.5),
            "rest6 exc 0.5": rest_exc(X, D, 6, 0.5),
            "odd rest2": rest_exc(X, D, 2, None, "odd"),
        }.items():
            B = monty(X, D, msg=m, dow=dow, comm=B_["c"], **B_["o"])
            Z[n] = B.mean(), m[0][D:, 0]
        Z["largest error"] = largest_error(X, D, dow), None
        Z["largest error, silence ignored"] = largest_error(X, D, dow, False), None
        Z["largest error rest2"] = largest_error(X, D, dow, True, 2), None
        ref = np.sqrt(((Z["rest2"][0] * 0 + B.b - T) ** 2).mean())
        top = T.argmax(1)
        for n, (P, j) in Z.items():
            R.append(
                dict(
                    i=i,
                    domain=e["domain"],
                    net=e["net"],
                    m=n,
                    rel=np.sqrt(((P - T) ** 2).mean()) / ref,
                    mx=np.sqrt(((P.max(1) - T.max(1)) ** 2).mean()) / ref,
                    hit=np.nan if j is None else (j == top).mean(),
                )
            )
    pd.DataFrame(R).to_csv(f"{Cc}/choice_{sys.argv[1]}.csv", index=False)
