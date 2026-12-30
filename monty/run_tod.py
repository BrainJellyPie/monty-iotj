"""Reports of the largest prediction error over a link without acknowledgment, against the resting rule: python run_tod.py"""

import sys, os, pickle, numpy as np, pandas as pd
from run_choice import *
from core import _ep
from run_loss import known
from run_conditions import rest_msg


def tod_loss(X, D, dow, ok):
    """gateway and receiver start from the same filter; the gateway does not know which messages arrive"""
    p = commission(X[:D], dow, **B_["c"])
    T, N = X.shape
    hh, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, hh]
    s = p["s"][hh]
    g = lambda x, t: warp((x - b[t]) / s[t], p["a"]) - p["mz"]
    raw = lambda z, t: b[t] + s[t] * unwarp(z + p["mz"], p["a"])
    Phi, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    S = [dict(m=p["z0"].copy(), P=p["Q"] * 0.5, exc=np.zeros(N), rp=np.ones(N)) for _ in range(2)]

    def pre(a, t):
        a["m"] = Phi @ a["m"]
        a["P"] = np.ascontiguousarray(Phi @ a["P"] @ Phi.T + Q)
        a["exc"] = a["exc"] * 0.8
        return raw(a["m"] + a["exc"], t)

    def upd(a, t, j, xp):
        e = abs(X[t, j] - xp[j])
        lo, hi = xp - e, xp + e
        y = g(X[t], t)[j]
        m, P = a["m"], a["P"]
        v = P[j, j]
        z = (y - m[j]) / np.sqrt(v)
        ga = min(1.0, 2.5 / max(abs(z), 1e-9))
        a["rp"][j] = 0.9 * a["rp"][j] + 0.1 * min(z * z, 100.0)
        ga *= min(1.0, (12.0 / a["rp"][j]) ** 2)
        c = P[:, j].copy()
        m = m + ga * c / v * (y - m[j])
        P = P - ga * 0.9999 * np.outer(c, c) / v
        k = np.zeros(N, bool)
        k[j] = True
        _ep(m, P, N, False, g(lo, t), g(hi, t), k, 3)
        a["exc"][j] = y - m[j]
        a["m"], a["P"] = m, (P + P.T) / 2
        q = np.clip(raw(m + a["exc"], t), lo, hi)
        q[j] = X[t, j]
        return q

    for t in range(D, T):
        xg = pre(S[0], t)
        xr = pre(S[1], t)
        j = int(np.argmax(np.abs(X[t] - xg)))
        upd(S[0], t, j, xg)
        out[t - D] = upd(S[1], t, j, xr) if ok[t] else xr
    return out


if __name__ == "__main__":
    E = pickle.load(open(Cc + "/test_sub.pkl", "rb"))
    R = []
    for i, e in enumerate(E):
        X, D = np.asarray(e["X"], float), e["D"]
        dow = pd.Timestamp(e["t0"]).dayofweek
        T = X[D:]
        R0 = rest_msg(X, D)[0]
        for q in (0, 0.02, 0.05, 0.1, 0.2, 0.3):
            ok = np.ones(len(X), bool)
            ok[D:] = np.random.default_rng(1000 + i).random(len(X) - D) >= q
            B = monty(X, D, msg=known(X, R0, ok), ok=ok, dow=dow, comm=B_["c"], **B_["o"])
            ref = np.sqrt(((B.b - T) ** 2).mean())
            for n, P in (("rest", B.mean()), ("largest error", tod_loss(X, D, dow, ok))):
                R.append(
                    dict(
                        i=i,
                        domain=e["domain"],
                        net=e["net"],
                        q=q,
                        m=n,
                        rel=np.sqrt(((P - T) ** 2).mean()) / ref,
                        mx=np.sqrt(((P.max(1) - T.max(1)) ** 2).mean()) / ref,
                    )
                )
    pd.DataFrame(R).to_csv(Cc + "/prediction_error.csv", index=False)
