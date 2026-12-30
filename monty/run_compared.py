"""Compared methods with the messages of the resting rule: python run_compared.py <classic|neural> <worker> <workers> [methods]"""

from paths import CACHE
import sys, os, pickle, time, json, numpy as np, pandas as pd, torch
import classic, nets
from core import *
from sklearn.ensemble import ExtraTreesRegressor

torch.set_num_threads(1)
Cc = CACHE


def classic_msg(X, D, dow, msg):
    """the nine classical methods, reading the messages of any reporting rule"""
    T, N = X.shape
    R, lo, hi = msg
    p = commission(X[:D], dow, **classic.CFG)
    B = Belief(p, D, T, R, lo, hi, X)
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = (X - b) / s
    H = np.where(np.isfinite(hi), (np.where(np.isfinite(hi), hi, 0) - b) / s, 1e6)
    L = T - D
    o = {}
    put = lambda z: b[D:] + s[D:] * z
    j = R[:, 0]
    sdv = {}
    o["Profile"] = b[D:]
    kf = dict(params=p, dow=dow, switch=False, msg=msg)
    for n, a in {
        "Kriging": dict(trunc=False, temporal=False),
        "Kalman filter": dict(trunc=False),
        "Robust Kalman": dict(trunc=False, huber=2.5, tau=12.0),
        "Truncated Kalman": dict(sweeps=1),
    }.items():
        q = monty(X, D, **kf, **a)
        o[n] = np.where(q.M, q.xr, q.raw(q.m))
        sdv[n] = np.sqrt(q.v) * q.sc
    o["Projected Kalman"] = put(
        classic._project(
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
    U, S, Vt = np.linalg.svd(Z[:D] - Z[:D].mean(0), full_matrices=False)
    r = 3
    V = Vt[:r].T
    F_ = (Z[:D] - Z[:D].mean(0)) @ V
    a = np.clip((F_[1:] * F_[:-1]).sum(0) / (F_[:-1] ** 2).sum(0), 0, 0.99)
    q = (F_[1:] - F_[:-1] * a).var(0)
    c, C = F_[-1].copy(), np.diag(q)
    rv = ((Z[:D] - Z[:D].mean(0) - F_ @ V.T) ** 2).mean()
    G = np.zeros((L, N))
    for t in range(D, T):
        c = a * c
        C = C * np.outer(a, a) + np.diag(q)
        v = V[j[t]]
        K = C @ v / (v @ C @ v + rv)
        c = c + K * (Z[t, j[t]] - Z[:D, j[t]].mean() - v @ c)
        C = C - np.outer(K, v @ C)
        G[t - D] = V @ c + Z[:D].mean(0)
    o["Temporal MF"] = put(G)
    mz = (X[np.arange(T), j] - X[:D].max(1).mean()) / X[:D].max(1).std()
    O = np.zeros((T, N))
    O[np.arange(T), j] = 1
    g = np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), we]
    lag = lambda A, k: np.r_[np.repeat(A[:1], k, 0), A[:-k]]
    q = np.c_[1.5 * mz, O, 0.5 * g[:, :2], 0.75 * lag(mz[:, None], 1), 0.5 * lag(O, 1)]
    d = ((q[D:, None] - q[None, :D]) ** 2).sum(2)
    i = np.argsort(d, 1)[:, :8]
    o["Analog hours"] = put(Z[:D][i].mean(1))
    q = np.c_[
        mz,
        j,
        O,
        g,
        lag(mz[:, None], 1),
        lag(mz[:, None], 2),
        lag(mz[:, None], 3),
        lag(O, 1),
        classic.pd_roll(mz, 6),
        classic.pd_roll(mz, 24),
    ]
    o["Extra Trees"] = put(
        ExtraTreesRegressor(200, min_samples_leaf=3, max_features=0.4, random_state=0, n_jobs=1)
        .fit(q[:D], Z[:D])
        .predict(q[D:])
    )
    B.sdv = sdv
    return o, B


def tensors_msg(X, D, dow, msg):
    """inputs of the neural methods for the messages of any reporting rule; a resting sensor has no upper bound"""
    p = commission(X[:D], dow)
    T, N = X.shape
    R, lo, hi = msg
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = np.clip((X - b) / s, -8, 8)
    M = np.zeros((T, N))
    np.put_along_axis(M, R, 1.0, 1)
    H = np.clip((np.where(np.isfinite(hi), hi, b + 8 * s) - b) / s, -4, 8)
    mm, ms = X[:D].max(1).mean(), X[:D].max(1).std() + 1e-6
    g = np.c_[
        np.clip((X[np.arange(T), R[:, 0]] - mm) / ms, -6, 6), np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), we
    ]
    w_ = s / np.sqrt((s[:D] ** 2).mean())
    A = np.corrcoef(Z[:D].T) - 2 * np.eye(N)
    K = min(8, N - 1)
    th = np.sort(A, 1)[:, -K][:, None]
    A = np.where(A >= th, np.maximum(A, 0.01), 0)
    A = A / A.sum(1, keepdims=True)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return dict(x=t(Z * M), m=t(M), h=t(H), g=t(g), y=t(Z), w=t(w_), A=t(A)), Belief(p, D, T, R, lo, hi, X), b, s


if __name__ == "__main__":
    mode, w, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    E = pickle.load(open(Cc + "/test.pkl", "rb"))
    out = Cc + ("/classical_resting" if mode == "classic" else "/neural_resting")
    os.makedirs(out, exist_ok=True)
    todo = list(range(len(E)))[w::W]
    kinds = sys.argv[4].split(",") if len(sys.argv) > 4 else list(nets.NETS)
    for i in todo:
        e = E[i]
        X, D = np.asarray(e["X"], float), e["D"]
        dow = pd.Timestamp(e["t0"]).dayofweek
        msg = message(X, D, "rest")
        t = time.time()
        if mode == "classic":
            o, B = classic_msg(X, D, dow, msg)
            np.savez_compressed(
                f"{out}/{i:03d}.npz",
                **{k: B.fix(v).astype("f4") for k, v in o.items()},
                **{"sd_" + k: v.astype("f4") for k, v in B.sdv.items()},
            )
        else:
            tv = None
            for k in kinds:
                f = f"{out}/{i:03d}_{k}.npz"
                if os.path.exists(f):
                    continue
                tv = tv or tensors_msg(X, D, dow, msg)
                P, B, v = nets.train_eval(X, D, dow, k, tv=tv)
                np.savez_compressed(f, P=B.fix(P).astype("f4"))
        print(i, e["net"], round(time.time() - t, 1), flush=True)
