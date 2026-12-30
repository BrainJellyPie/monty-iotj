"""Quantized readings of all sensors and principal components, read by the filter."""

from paths import FILTERS
import json, numpy as np
from core import *
from core import _ep

B_ = json.load(open(FILTERS))["steady"]
B_["c"]["warps"] = WARPS


def lloyd(x, b, it=60):
    """levels and limits of the scalar quantizer with 2^b cells that has the smallest squared error on the commissioning phase"""
    n = 2**b
    c = np.quantile(x, (np.arange(n) + 0.5) / n)
    xs = np.sort(x)
    for _ in range(it):
        e = (c[1:] + c[:-1]) / 2
        k = np.searchsorted(e, xs)
        s = np.bincount(k, xs, n)
        m = np.bincount(k, minlength=n)
        c = np.sort(np.where(m > 0, s / np.maximum(m, 1), c))
    e = (c[1:] + c[:-1]) / 2
    k = np.searchsorted(e, xs)
    v = np.array([xs[k == a].var() + 1e-4 if (k == a).any() else 1e-2 for a in range(n)])
    return c, np.r_[-np.inf, e, np.inf], v


def vector(X, D, dow, b, every=1, cut=False):
    """all readings with b bits each, every given number of hours, read by the filter of the balanced version"""
    p = commission(X[:D], dow, **B_["c"])
    T, N = X.shape
    h, we = calendar(T, dow)
    m0 = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = warp((X - m0) / s, p["a"]) - p["mz"]
    c, e, v = lloyd(Z[:D].ravel(), b)
    m, P = p["z0"].copy(), p["Q"] * 0.5
    F, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    I = np.eye(N)
    for t in range(D, T):
        m = F @ m
        P = F @ P @ F.T + Q
        lo = np.full(N, -np.inf)
        hi = np.full(N, np.inf)
        if (t - D) % every == 0:
            k = np.searchsorted(e[1:-1], Z[t])
            lo, hi = e[k], e[k + 1]
            if cut:
                P = np.ascontiguousarray(P)
                _ep(
                    m,
                    P,
                    N,
                    False,
                    np.where(np.isfinite(lo), lo, -1e18),
                    np.where(np.isfinite(hi), hi, 1e18),
                    np.zeros(N, bool),
                    3,
                )
                P = (P + P.T) / 2
            else:
                S = P + np.diag(v[k])
                K = np.linalg.solve(S, P).T
                m = m + K @ (c[k] - m)
                P = P - K @ P
                P = (P + P.T) / 2
        out[t - D] = m0[t] + s[t] * unwarp(np.clip(m, lo, hi) + p["mz"], p["a"])
    return out, m0[D:]


def parts(X, D, dow, r, levels=256):
    """scores of the first r principal components with 8 bits each"""
    p = commission(X[:D], dow, ridge=0.1, shrink=0.1, hetero=0.5)
    T, N = X.shape
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = (X - b) / s - p["mz"]
    V = np.linalg.eigh(np.cov((X[:D] - b[:D]).T))[1][:, -r:]
    Y = ((X - b) - s * p["mz"]) @ V
    a0, a1 = Y[:D].min(0), Y[:D].max(0)
    g = (a1 - a0) * 2 / levels
    mid = (a0 + a1) / 2
    Y = mid + np.clip(np.round((Y - mid) / g), -levels // 2, levels // 2) * g
    m, P = p["z0"].copy(), p["Q"] * 0.5
    F, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    for t in range(D, T):
        m = F @ m
        P = F @ P @ F.T + Q
        A = (V * s[t][:, None]).T
        S = A @ P @ A.T + np.diag(g**2 / 12 + 1e-6)
        K = np.linalg.solve(S, A @ P).T
        m = m + K @ (Y[t] - A @ m)
        P = P - K @ A @ P
        P = (P + P.T) / 2
        out[t - D] = b[t] + s[t] * (m + p["mz"])
    return out, b[D:]
