"""Complete receiver for two or four principal components: python run_components.py inputs <worker 0 or 1> | merge | eval"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble

torch.set_num_threads(1)
SET = (
    (0.1, 0.1, 0.5, 0.0, True),
    (0.02, 0.02, 0.0, 0.0, True),
    (0.1, 0.1, 0.5, 2.5, True),
    (0.1, 0.1, 0.5, 0.0, False),
)


def linear_parts(X, D, dow, c, ok, k):
    """Kalman filter that reads the k first principal components, one after the other"""
    ridge, shrink, het, huber, temporal = c
    p = commission(X[:D], dow, ridge=ridge, shrink=shrink, hetero=het, eb=0.5, rho=0.985)
    T, N = X.shape
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = (X - b) / s - p["mz"]
    W = np.linalg.eigh(np.cov((X[:D] - b[:D]).T))[1][:, ::-1][:, :k]
    W = W * np.sign(W.sum(0))
    m, P = p["z0"].copy(), p["Q"] * 0.5
    Phi, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    var = np.zeros((T - D, N))
    su = np.zeros((T - D, k))
    for t in range(D, T):
        if temporal:
            m = Phi @ m
            P = Phi @ P @ Phi.T + Q
        else:
            m = np.zeros(N)
            P = p["C"].copy()
        if ok[t]:
            for q in range(k):
                a = W[:, q] * s[t]
                c_ = P @ a
                v = max(a @ c_, 1e-9)
                e = a @ Z[t] - a @ m
                su[t - D, q] = e / np.sqrt(v)
                g = min(1.0, huber / max(abs(su[t - D, q]), 1e-9)) if huber else 1.0
                m = m + g * c_ / v * e
                P = P - g * 0.9999 * np.outer(c_, c_) / v
                P = (P + P.T) / 2
        out[t - D] = b[t] + s[t] * (m + p["mz"])
        var[t - D] = np.maximum(np.diag(P), 1e-8) * s[t] ** 2
    return out, var, su, W, (X - b) @ W


def score_parts(X, D, dow, k, ok=None):
    T, N = X.shape
    ok = np.ones(T, bool) if ok is None else ok
    B = monty(
        X,
        D,
        dow=dow,
        msg=gen(X, D, "robin", ok=np.zeros(T, bool)),
        ok=np.zeros(T, bool),
        comm=BANK[MAIN]["c"],
        **BANK[MAIN]["o"],
    )
    b, s = B.b, B.sc

    def est(X, D):
        r = [linear_parts(X, D, dow, c, ok[: len(X)], k) for c in SET]
        W = r[0][3]
        b_, s_ = frame(X, D, dow, BANK[MAIN]["c"])
        q = []
        for a in range(k):
            y = np.repeat(((X - b_) @ W[:, a])[:, None], N, 1)
            v = recall_inputs(y, D, np.zeros((len(X), 1), int), ok[: len(X)], dow)
            v = np.delete(v, np.s_[2 : 2 + N], 1)
            q.append(np.delete(v, np.s_[-2 - N : -2], 1))
        q = np.hstack(q)
        m = ExtraTreesRegressor(120, min_samples_leaf=3, max_features=0.4, random_state=0, n_jobs=1).fit(
            q[:D], ((X - b_) / s_)[:D]
        )
        return [a[0] for a in r] + [b_[D:] + s_[D:] * m.predict(q[D:]), b_[D:]], r

    P, r = est(X, D)
    D1 = int(round(D * 0.7 / 24)) * 24
    Q, _ = est(X[:D], D1)
    e = np.array([np.sqrt(((p - X[D1:D]) ** 2).mean()) for p in Q])
    rs = np.clip(np.log(e / e[-1]), -2, 2)
    y = lambda x: (x - b) / s
    L = T - D
    P = np.stack([y(p) for p in P], 2)
    sd = np.sqrt(r[0][1]) / s
    A = X[:D]
    share = np.bincount(np.argmax(A, 1), minlength=N) / D
    Z = (A - A.mean(0)) / (A.std(0) + 1e-6)
    com = Z.mean(1)
    p0 = commission(A, dow, **BANK[MAIN]["c"])["sd"]
    stat = np.c_[
        np.log(p0 / np.median(p0)),
        share * 3,
        (Z * com[:, None]).mean(0) / (com.std() + 1e-6),
        (Z[24:] * Z[:-24]).mean(0),
        (A.mean(0) - A.mean()) / (A.mean(0).std() + 1e-6),
    ]
    z0 = np.zeros((L, N, 1))
    V4 = np.zeros((N, 4))
    V4[:, :k] = r[0][3] * np.sqrt(N)
    sens = np.concatenate(
        [
            np.clip(P, -6, 6) / 2,
            np.log(sd + 0.02)[..., None],
            P.std(2, keepdims=True),
            z0 + 2,
            z0,
            z0,
            z0,
            np.zeros((L, N, 3)),
            z0,
            z0,
            z0,
            z0 - 1,
            np.broadcast_to(stat, (L, N, 5)),
            np.broadcast_to(V4, (L, N, 4)),
        ],
        2,
    )
    h = np.arange(D, T)
    ev = (
        np.stack(
            [
                pd.Series(np.where(ok[D:], np.minimum(np.abs(a[2]).mean(1), 10), np.nan))
                .ewm(halflife=36, ignore_na=True)
                .mean()
                .fillna(1)
                .values
                for a in r
            ],
            1,
        )
        / 3
    )
    Y = r[0][4]
    sc = (Y - Y[:D].mean(0)) / (Y[:D].std(0) + 1e-6)
    hh, we = calendar(T, dow)
    pad = lambda a: np.c_[a, np.zeros((len(a), 4 - k))]
    o = ok[D:, None]
    glob = np.c_[
        pad(np.where(o, np.clip(r[0][2], -8, 8), 0) / 3),
        pad(np.where(o, np.clip(sc[D:], -6, 6), 0) / 2),
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        we[D:],
        np.full(L, np.log(N / 25)),
        np.log((h - D) / 24 + 1) / 3,
        np.full(L, k / 4),
        ~ok[D:],
        np.full(L, np.log(D / 336)),
        ev,
        np.broadcast_to(rs, (L, 6)),
    ]
    return (
        dict(
            P=P.astype("f4"),
            sd=sd.astype("f4"),
            cap=np.full((L, N), 9.0, "f4"),
            rep=np.zeros((L, N), bool),
            f=sens.astype("f4"),
            g=glob.astype("f4"),
            y=y(X[D:]).astype("f4"),
            w=(s / np.sqrt((s**2).mean())).astype("f4"),
        ),
        B,
    )


if __name__ == "__main__" and sys.argv[1] == "inputs":
    w = int(sys.argv[2])
    E = pickle.load(open(Cc + "/pretrain.pkl", "rb"))
    rng = np.random.default_rng(7)
    F = {}
    t = time.time()
    for i, e in enumerate(E):
        X, D, ok = np.asarray(e["X"], float), e["D"], None
        dow = pd.Timestamp(e["t0"]).dayofweek
        u = rng.random(2)
        k = int(rng.choice([2, 4]))
        if u[0] > 0.85:
            ok = np.ones(len(X), bool)
            ok[D:] = rng.random(len(X) - D) > rng.uniform(0.05, 0.4)
        if u[1] > 0.85:
            c = int(rng.choice([4, 7, 10])) * 24
            X = X[D - c :]
            dow = (dow + (D - c) // 24) % 7
            D = c
            ok = None if ok is None else ok[-len(X) :]
        if i % 2 != w:
            continue
        f, _ = score_parts(X, D, dow, k, ok)
        f = {q: (v.astype("f2") if v.dtype == np.float32 else v) for q, v in f.items()}
        f["domain"], f["net"] = e["domain"], e["net"]
        F[i] = f
        if i % 50 == w:
            print(i, round(time.time() - t), flush=True)
    pickle.dump(F, open(f"{Cc}/inputs_parts_{w}.pkl", "wb"), protocol=4)
    print("done", len(F), round(time.time() - t))
if __name__ == "__main__" and sys.argv[1] == "merge":
    F = {**pickle.load(open(Cc + "/inputs_parts_0.pkl", "rb")), **pickle.load(open(Cc + "/inputs_parts_1.pkl", "rb"))}
    pickle.dump([F[i] for i in sorted(F)], open(Cc + "/inputs_parts.pkl", "wb"), protocol=4)
    print(len(F))
if __name__ == "__main__" and sys.argv[1] == "eval":
    ns = nets_of("parts", (0,))
    fo = open(f"{Cc}/component_receivers_0.jsonl", "w")
    for part, K in (("test", (2,)), ("test_sub", (2, 4))):
        for i, e in enumerate(pickle.load(open(f"{Cc}/{part}.pkl", "rb"))):
            X, D = np.asarray(e["X"], float), e["D"]
            dow = pd.Timestamp(e["t0"]).dayofweek
            T = X[D:]
            N = X.shape[1]
            D1 = int(round(D * 0.7 / 24)) * 24
            for k in K:
                f, M = score_parts(X, D, dow, k)
                g, G = score_parts(X[:D], D1, dow, k)
                R = {"components | single": (M.b + M.sc * f["P"][..., 0], G.b + G.sc * g["P"][..., 0])}
                if ns:
                    R["components | complete"] = ensemble(ns, f, M)[0], ensemble(ns, g, G)[0]
                for n, (P, Q) in R.items():
                    off = float((X[D1:D].max(1) - Q.max(1)).mean())
                    er = P.max(1) - T.max(1)
                    fo.write(
                        json.dumps(
                            dict(
                                part=part,
                                i=i,
                                domain=e["domain"],
                                net=e["net"],
                                N=N,
                                m=n,
                                k=k,
                                every=1,
                                bits=8 * k,
                                all=float(np.sqrt(((P - T) ** 2).mean())),
                                ref=float(np.sqrt(((M.b - T) ** 2).mean())),
                                mx=float(np.sqrt((er**2).mean())),
                                mxc=float(np.sqrt(((er + off) ** 2).mean())),
                            )
                        )
                        + "\n"
                    )
    fo.close()
    print("done")
