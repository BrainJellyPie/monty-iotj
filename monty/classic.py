"""Classical methods. All use the profile, scale and field dynamics that MONTY's commissioning step learns, so they differ only in how they use a message."""

import numpy as np, numba as nb, json, os
from core import *
from sklearn.ensemble import ExtraTreesRegressor

CFG = dict(ridge=0.1, shrink=0.1, eb=0.5, hetero=0.5, rho=0.985)


@nb.njit(cache=True)
def _project(Y, HI, R, z0, Phi, Q, D):
    """Kalman filter whose mean is projected onto the inequalities (quadratic program, Hildreth's method)"""
    T, N = Y.shape
    out = np.zeros((T - D, N))
    m = z0.copy()
    P = Q * 0.5
    PT = np.ascontiguousarray(Phi.T)
    for t in range(D, T):
        m = Phi @ m
        P = Phi @ np.ascontiguousarray(P) @ PT + Q
        j = R[t, 0]
        s = P[j, j] * 1.0001
        K = P[:, j] / s
        m = m + K * (Y[t, j] - m[j])
        P = P - np.outer(K, P[j])
        P = (P + P.T) / 2
        x = m.copy()
        lam = np.zeros(N)
        for _ in range(50):
            ch = 0.0
            for i in range(N):
                if i == j or P[i, i] < 1e-9:
                    continue
                d = max(lam[i] + (x[i] - HI[t, i]) / P[i, i], 0.0) - lam[i]
                if abs(d) > 1e-9:
                    lam[i] += d
                    x -= P[:, i] * d
                    ch = max(ch, abs(d) * np.sqrt(P[i, i]))
            if ch < 1e-4:
                break
        m = x
        out[t - D] = m
        out[t - D, j] = Y[t, j]
    return out


def setup(X, D, dow, comm=None):
    T, N = X.shape
    p = commission(X[:D], dow, **(comm or CFG))
    m0, s0 = X[:D].mean(0), X[:D].std(0) + 1e-6
    R = report(X, m0, s0)
    ok = np.ones(T, bool)
    lo, hi = bounds(X, R, ok, m0, s0, "max")
    B = Belief(p, D, T, R, lo, hi, X)
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    return p, B, R, (X - b) / s, (hi - b) / s, b, s


def classic(X, D, dow):
    """name -> (estimate without the upper bound, filter)"""
    T, N = X.shape
    p, B, R, Z, H, b, s = setup(X, D, dow)
    L = T - D
    out = {}
    put = lambda z: b[D:] + s[D:] * z
    j = R[:, 0]
    out["Profile"] = b[D:]
    kf = dict(params=p, dow=dow, switch=False)
    for n, o in {
        "Kriging": dict(trunc=False, temporal=False),
        "Kalman filter": dict(trunc=False),
        "Robust Kalman": dict(trunc=False, huber=2.5, tau=12.0),
        "Truncated Kalman": dict(sweeps=1),
    }.items():
        q = monty(X, D, **kf, **o)
        out[n] = np.where(q.M, q.xr, q.raw(q.m))
        out["_v_" + n] = np.sqrt(q.v) * q.sc
    out["Projected Kalman"] = put(
        _project(
            np.ascontiguousarray(Z - p["mz"]),
            np.ascontiguousarray(H - p["mz"]),
            R.astype(np.int64),
            p["z0"],
            p["Phi"],
            p["Q"],
            D,
        )
        + p["mz"]
    )
    # low-rank temporal factorisation, r = 3, updated online
    U, S, Vt = np.linalg.svd(Z[:D] - Z[:D].mean(0), full_matrices=False)
    r = 3
    V = Vt[:r].T
    F_ = (Z[:D] - Z[:D].mean(0)) @ V
    a = np.clip((F_[1:] * F_[:-1]).sum(0) / (F_[:-1] ** 2).sum(0), 0, 0.99)
    q = (F_[1:] - F_[:-1] * a).var(0)
    c, C = F_[-1].copy(), np.diag(q)
    rv = ((Z[:D] - Z[:D].mean(0) - F_ @ V.T) ** 2).mean()
    W = np.zeros((L, N))
    for t in range(D, T):
        c = a * c
        C = C * np.outer(a, a) + np.diag(q)
        v = V[j[t]]
        K = C @ v / (v @ C @ v + rv)
        c = c + K * (Z[t, j[t]] - Z[:D, j[t]].mean() - v @ c)
        C = C - np.outer(K, v @ C)
        W[t - D] = V @ c + Z[:D].mean(0)
    out["Temporal MF"] = put(W)
    # hours of the commissioning phase whose messages look alike
    mz = (X[np.arange(T), j] - X[:D].max(1).mean()) / X[:D].max(1).std()
    O = np.zeros((T, N))
    O[np.arange(T), j] = 1
    h, we = calendar(T, dow)
    g = np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), we]
    lag = lambda A, k: np.r_[np.repeat(A[:1], k, 0), A[:-k]]
    q = np.c_[1.5 * mz, O, 0.5 * g[:, :2], 0.75 * lag(mz[:, None], 1), 0.5 * lag(O, 1)]
    d = ((q[D:, None] - q[None, :D]) ** 2).sum(2) if N < 60 else None
    i = np.argsort(d, 1)[:, :8]
    out["Analog hours"] = put(Z[:D][i].mean(1))
    q = np.c_[
        mz,
        j,
        O,
        g,
        lag(mz[:, None], 1),
        lag(mz[:, None], 2),
        lag(mz[:, None], 3),
        lag(O, 1),
        pd_roll(mz, 6),
        pd_roll(mz, 24),
    ]
    out["Extra Trees"] = put(
        ExtraTreesRegressor(200, min_samples_leaf=3, max_features=0.4, random_state=0, n_jobs=1)
        .fit(q[:D], Z[:D])
        .predict(q[D:])
    )
    return out, B


def pd_roll(a, w):
    c = np.cumsum(np.r_[0, a])
    t = np.arange(1, len(a) + 1)
    s = np.maximum(t - w, 0)
    return (c[t] - c[s]) / (t - s)
