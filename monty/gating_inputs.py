"""Inputs of the gating network, and its training periods for one kind of message: python gating_inputs.py <main|open|turn|score> <name of the inputs>
main: resting rule with its bounds; open: the same messages without bounds (silence ignored); turn: round robin; score: first principal component,
or the network mean if the variable SUMMARY is set to mean"""

from paths import CACHE
import sys, os, pickle, time, numpy as np, pandas as pd
import gating
from gating import *
from run_conditions import rest_msg
from run_loss import known

Cc = CACHE


def gen(X, D, rule="rest", h=2, k=1, ok=None, free=False):
    """messages of a rule and the bounds that the receiver derives from those that arrive"""
    T, N = X.shape
    ok = np.ones(T, bool) if ok is None else ok
    if rule == "rest":
        R, lo, hi = known(X, rest_msg(X, D, h, k)[0], ok, h)
    elif rule == "robin":
        R, lo, hi = message(X, D, "robin", k, ok)
        free = True
    else:
        R, lo, hi = message(X, D, rule, k, ok)
    if free:
        lo, hi = np.full((T, N), -np.inf), np.full((T, N), np.inf)
    return R, lo, hi


def F3(X, D, dow, rule="rest", h=2, k=1, ok=None, free=False):
    def replay(X_, D_, dow_, rule_, k_):
        D1 = int(round(D * 0.7 / 24)) * 24
        e = X[:D]
        m = gen(e, D1, rule, h, k, None, free)
        r = []
        for q in BANK.values():
            B = monty(e, D1, dow=dow, msg=m, comm=q["c"], **q["o"])
            r.append(np.sqrt(((B.mean() - X[D1:D])[~B.M] ** 2).mean()))
        b, s = frame(e, D1, dow, BANK[MAIN]["c"])
        y = recall(e, D1, D1, m[0], np.ones(D, bool), dow, b, s, 60)
        r.append(np.sqrt(((B.fix(b[D1:] + s[D1:] * y) - X[D1:D])[~B.M] ** 2).mean()))
        B0 = np.sqrt(((B.fix(B.b) - X[D1:D])[~B.M] ** 2).mean())
        return np.log((np.array(r + [B0]) + 1e-9) / (B0 + 1e-9))

    gating.replay = replay
    return gating.features(X, D, dow, "max", k, ok=ok, msg=gen(X, D, rule, h, k, ok, free))


def score(X, D, dow, ok=None):
    """six estimators that read the score of the first principal component of all readings"""
    from run_mean import linear

    T, N = X.shape
    ok = np.ones(T, bool) if ok is None else ok
    Pk, V = [], []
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
        r = [
            linear2(X, D, dow, c, ok[: len(X)])
            for c in (
                (0.1, 0.1, 0.5, 2.5, True),
                (0.02, 0.02, 0.0, 0.0, True),
                (0.1, 0.1, 0.5, 1.5, True),
                (0.1, 0.1, 0.5, 0.0, False),
            )
        ]
        w = r[0][3]
        b_, s_ = frame(X, D, dow, BANK[MAIN]["c"])
        y = ((X - b_) @ w)[:, None]
        y = np.repeat(y, X.shape[1], 1)
        Z = np.zeros((len(X), 1), int)
        q = recall_inputs(y, D, Z, ok[: len(X)], dow)
        q = np.delete(q, np.s_[2 : 2 + X.shape[1]], 1)
        q = np.delete(q, np.s_[-2 - X.shape[1] : -2], 1)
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
        ],
        2,
    )
    h = np.arange(D, T)
    ev = (
        np.stack(
            [
                pd.Series(np.where(ok[D:], np.minimum(np.abs(a[2]), 10), np.nan))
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
    sc = (r[0][4] - r[0][4][:D].mean()) / (r[0][4][:D].std() + 1e-6)
    hh, we = calendar(T, dow)
    glob = np.c_[
        np.where(ok[D:], np.clip(r[0][2], -8, 8), 0) / 3,
        np.where(ok[D:], np.clip(sc[D:], -6, 6), 0) / 2,
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        we[D:],
        np.full(L, np.log(N / 25)),
        np.log((h - D) / 24 + 1) / 3,
        np.zeros(L),
        np.zeros(L),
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


SUM = os.environ.get("SUMMARY", "pc")  # number that describes all sensors: first principal component or network mean


def linear2(X, D, dow, c, ok):
    ridge, shrink, het, huber, temporal = c
    p = commission(X[:D], dow, ridge=ridge, shrink=shrink, hetero=het, eb=0.5, rho=0.985)
    T, N = X.shape
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = (X - b) / s - p["mz"]
    w = np.ones(N) / np.sqrt(N) if SUM == "mean" else np.linalg.eigh(np.cov((X[:D] - b[:D]).T))[1][:, -1]
    w = w * np.sign(w.sum())
    m, P = p["z0"].copy(), p["Q"] * 0.5
    Phi, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    var = np.zeros((T - D, N))
    su = np.zeros(T - D)
    for t in range(D, T):
        if temporal:
            m = Phi @ m
            P = Phi @ P @ Phi.T + Q
        else:
            m = np.zeros(N)
            P = p["C"].copy()
        if ok[t]:
            a = w * s[t]
            c_ = P @ a
            v = a @ c_
            e = a @ Z[t] - a @ m
            su[t - D] = e / np.sqrt(v)
            g = min(1.0, huber / max(abs(su[t - D]), 1e-9)) if huber else 1.0
            m = m + g * c_ / v * e
            P = P - g * 0.9999 * np.outer(c_, c_) / v
        out[t - D] = b[t] + s[t] * (m + p["mz"])
        var[t - D] = np.maximum(np.diag(P), 1e-8) * s[t] ** 2
    return out, var, su, w, (X - b) @ w


if __name__ == "__main__":
    mode, out = sys.argv[1], f"{CACHE}/inputs_{sys.argv[2]}.pkl"
    E = pickle.load(open(Cc + "/pretrain.pkl", "rb"))
    rng = np.random.default_rng(7)
    F = []
    t = time.time()
    for i, e in enumerate(E):
        X, D, k, ok = np.asarray(e["X"], float), e["D"], 1, None
        dow = pd.Timestamp(e["t0"]).dayofweek
        u = rng.random(3)
        h = int(rng.choice([1, 2, 2, 2, 3, 6]))
        rule = "rest"
        if u[0] > 0.85 and mode != "score":
            k = int(rng.choice([2, 3, 5]))
        if u[1] > 0.85:
            ok = np.ones(len(X), bool)
            ok[D:] = rng.random(len(X) - D) > rng.uniform(0.05, 0.4)
        if rng.random() < 0.25:
            rule = "max"
        if u[2] > 0.85:
            c = int(rng.choice([4, 7, 10])) * 24
            X = X[D - c :]
            dow = (dow + (D - c) // 24) % 7
            D = c
            ok = None if ok is None else ok[-len(X) :]
        f, _ = (
            score(X, D, dow, ok)
            if mode == "score"
            else F3(X, D, dow, "robin" if mode == "turn" else rule, h, k, ok, mode == "open")
        )
        f = {q: (v.astype("f2") if v.dtype == np.float32 else v) for q, v in f.items()}
        f["domain"], f["net"] = e["domain"], e["net"]
        F.append(f)
        if i % 100 == 0:
            print(i, round(time.time() - t), flush=True)
    pickle.dump(F, open(out, "wb"), protocol=4)
    print("done", len(F), round(time.time() - t))
