"""Messages compared under equal conditions, bias corrections in place of the inequalities, and joint disturbances: python run_messages.py <msg|msg2|len|len4|bias|stress> <worker> <workers>"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
import gating_inputs
from gating_inputs import *
from receiver import nets_of, ensemble
from run_conditions import base, rest_msg, steady
from run_choice import rest_exc, largest_error
from length_lib import vector, parts

torch.set_num_threads(1)


def both_msg(X, D, h=2, ok=None):
    """the highest sensor and the highest of the other sensors that do not rest; the first reading bounds all sensors, the second one those that do not rest"""
    T, N = X.shape
    ok = np.ones(T, bool) if ok is None else ok
    R = np.zeros((T, 2), int)
    lo = np.full((T, N), -np.inf)
    hi = np.full((T, N), np.inf)
    last = np.full(N, -(10**6))
    seen = np.full(N, -(10**6))
    for t in range(T):
        r = t - last <= h
        r = r if r.sum() < N - 2 else np.zeros(N, bool)
        a = int(np.argmax(X[t]))
        r[a] = True
        b = int(np.argmax(np.where(r, -np.inf, X[t])))
        R[t] = a, b
        last[[a, b]] = t
        if ok[t]:
            q = t - seen <= h
            q[a] = True
            hi[t] = np.where(q, X[t, a], X[t, b])
            seen[[a, b]] = t
    return R, lo, hi


def F_both(X, D, dow, h=2, ok=None):
    def replay(X_, D_, dow_, rule_, k_):
        D1 = int(round(D * 0.7 / 24)) * 24
        e = X[:D]
        m = both_msg(e, D1, h)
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
    return gating.features(X, D, dow, "max", 2, ok=ok, msg=both_msg(X, D, h, ok))


def kalman_shift(X, D, dow, msg, c, bank=MAIN):
    """robust Kalman filter without inequalities that expects a named sensor c standard deviations above its prediction"""
    p = commission(X[:D], dow, **BANK[bank]["c"])
    hb, ta, me = (BANK[bank]["o"][q] for q in ("huber", "tau", "memo"))
    T, N = X.shape
    hh, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, hh]
    s = p["s"][hh]
    Z = warp((X - b) / s, p["a"]) - p["mz"]
    m, P = p["z0"].copy(), p["Q"] * 0.5
    F, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    exc = np.zeros(N)
    rp = np.ones(N)
    J = msg[0][:, 0]
    for t in range(D, T):
        m = F @ m
        P = F @ P @ F.T + Q
        exc *= 0.8
        j = J[t]
        v = P[j, j]
        z = (Z[t, j] - m[j]) / np.sqrt(v) - c
        ga = min(1.0, hb / max(abs(z), 1e-9))
        rp[j] = me * rp[j] + (1 - me) * min(z * z, 100.0)
        ga *= min(1.0, (ta / rp[j]) ** 2)
        k = P[:, j].copy()
        m = m + ga * k / np.sqrt(v) * z
        P = P - ga * 0.9999 * np.outer(k, k) / v
        P = (P + P.T) / 2
        exc[j] = Z[t, j] - m[j]
        sd = np.sqrt(np.maximum(np.diag(P), 1e-8))
        q = b[t] + s[t] * sum(wt * unwarp(m + exc + x * sd + p["mz"], p["a"]) for x, wt in zip(*GH)) / GH[1].sum()
        q[j] = X[t, j]
        out[t - D] = q
    return out, b[D:]


OUT = dict(
    msg="messages", msg2="messages_two", len="lengths", len4="lengths_four", bias="bias", stress="joint"
)  # output of each comparison
if __name__ == "__main__":
    mode, w, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    fo = open(f"{Cc}/{OUT[mode]}_{w}.jsonl", "w")
    E = pickle.load(open(Cc + ("/test_sub.pkl" if mode in ("len", "len4", "stress") else "/test.pkl"), "rb"))
    full = nets_of("main")
    turn, scr, mnn = nets_of("turn", (0,)), nets_of("score", (0,)), nets_of("mean", (0,))
    bth = nets_of("both", (0,))
    hi_ = lambda k: BANK[k]

    def put(**k):
        fo.write(json.dumps({a: (float(b) if isinstance(b, (np.floating, float)) else b) for a, b in k.items()}) + "\n")
        fo.flush()

    def filt(msg_of, bank=MAIN, free=False):
        def f(X, D, dow):
            m = msg_of(X, D)
            if free:
                m = (m[0], np.full(X.shape, -np.inf), np.full(X.shape, np.inf))
            B = monty(X, D, dow=dow, msg=m, k=m[0].shape[1], comm=BANK[bank]["c"], **BANK[bank]["o"])
            return B.mean(), B.b

        return f

    def comp(ns, feat):
        def f(X, D, dow):
            z, M = feat(X, D, dow)
            return ensemble(ns, z, M)[0], M.b

        return f

    def summ(kind, ns=None):
        def f(X, D, dow):
            gating_inputs.SUM = kind
            z, M = score(X, D, dow)
            gating_inputs.SUM = "pc"
            return (M.b + M.sc * z["P"][..., 0] if ns is None else ensemble(ns, z, M)[0]), M.b

        return f

    def msgf(m_of, ns):  # complete receiver of MONTY for messages of another rule
        def f(X, D, dow):
            F3(X, D, dow)
            m = m_of(X, D)
            z, M = gating.features(X, D, dow, "max", m[0].shape[1], msg=m)
            return ensemble(ns, z, M)[0], M.b

        return f

    def run(name, f, b0, X, D, dow, bits, every=1, **k):
        P, b = f(X, D, dow)
        T = X[D:]
        D1 = int(round(D * 0.7 / 24)) * 24
        Q, _ = f(X[:D], D1, dow)
        off = float((X[D1:D].max(1) - Q.max(1)).mean())
        t = np.arange(len(T))
        e = P.max(1) - T.max(1)
        j = T.argmax(1)
        rk = (-P).argsort(1).argsort(1)[t, j]
        put(
            **b0,
            m=name,
            bits=bits,
            every=every,
            **k,
            all=np.sqrt(((P - T) ** 2).mean()),
            ref=np.sqrt(((b - T) ** 2).mean()),
            mx=np.sqrt((e**2).mean()),
            mxc=np.sqrt(((e + off * (np.abs(e) > 1e-9)) ** 2).mean()),
            hit=(rk == 0).mean(),
            three=(rk <= 2).mean(),
        )

    for i, e in list(enumerate(E))[w::W]:
        X, D = np.asarray(e["X"], float), e["D"]
        dow = pd.Timestamp(e["t0"]).dayofweek
        T, N = X.shape
        b0 = dict(i=i, domain=e["domain"], net=e["net"], N=N)
        ix = int(np.ceil(np.log2(N)))
        t0 = time.time()
        le = lambda X, D, dow: (largest_error(X, D, dow), frame(X, D, dow, BANK[MAIN]["c"])[0][D:])
        if mode == "msg":
            r = lambda n, f, b, ev=1: run(n, f, b0, X, D, dow, b, ev)
            r("maximum | single", filt(lambda X, D: message(X, D)), 8 + ix)
            r("maximum, ignored | single", filt(lambda X, D: message(X, D), free=True), 8 + ix)
            r("maximum | complete", comp(full, lambda X, D, dow: F3(X, D, dow, rule="max")), 8 + ix)
            r("resting | single", filt(lambda X, D: rest_msg(X, D)), 8 + ix)
            r("resting | complete", comp(full, F3), 8 + ix)
            r("both | single", filt(both_msg), 2 * (8 + ix))
            r("both | complete0", comp(full, F_both), 2 * (8 + ix))
            if bth:
                r("both | complete", comp(bth, F_both), 2 * (8 + ix))
            r("exception | single", filt(lambda X, D: rest_exc(X, D, 2, 0.5)), 8 + ix)
            r("exception | complete", msgf(lambda X, D: rest_exc(X, D, 2, 0.5), full), 8 + ix)
            r("unusual | single", filt(lambda X, D: rest_exc(X, D, 2, None, "odd")), 8 + ix)
            r("error | single", le, 8 + ix)
            r("robin | single", filt(lambda X, D: message(X, D, "robin"), "trusting", True), 8)
            r("robin | complete", comp(turn, lambda X, D, dow: F3(X, D, dow, rule="robin")), 8)
            r("component | single", summ("pc"), 8)
            r("component | complete", summ("pc", scr), 8)
            r("mean | single", summ("mean"), 8)
            r("mean | complete", summ("mean", mnn), 8)
            for ev in (2, 3, 4, 6):
                r(f"all readings, {ev} h", lambda X, D, dow: vector(X, D, dow, 8, ev), 8 * N, ev)
        if mode == "msg2":  # messages with two numbers
            r = lambda n, f, b, ev=1: run(n, f, b0, X, D, dow, b, ev)
            r("robin 2 | single", filt(lambda X, D: message(X, D, "robin", 2), "trusting", True), 16)
            r("robin 2 | complete", comp(turn, lambda X, D, dow: F3(X, D, dow, rule="robin", k=2)), 16)
            r("components 2 | single", lambda X, D, dow: parts(X, D, dow, 2), 16)
            r("resting 2 | single", filt(lambda X, D: rest_msg(X, D, 2, 2)), 2 * (8 + ix))
            r("resting 2 | complete", comp(full, lambda X, D, dow: F3(X, D, dow, k=2)), 2 * (8 + ix))
        if mode == "len4":  # round robin with four readings
            k = 4
            run(
                "robin | complete",
                comp(turn, lambda X, D, dow: F3(X, D, dow, rule="robin", k=k)),
                b0,
                X,
                D,
                dow,
                8 * k,
                k=k,
            )
            run(
                "robin | single",
                filt(lambda X, D: message(X, D, "robin", k), "trusting", True),
                b0,
                X,
                D,
                dow,
                8 * k,
                k=k,
            )
        if mode == "len":
            r = lambda n, f, b, ev=1, **k: run(n, f, b0, X, D, dow, b, ev, **k)
            for k in (1, 2, 3, 5):
                r("resting | complete", comp(full, lambda X, D, dow: F3(X, D, dow, k=k)), k * (8 + ix), k=k)
                r("resting | single", filt(lambda X, D: rest_msg(X, D, 2, k)), k * (8 + ix), k=k)
                r("robin | complete", comp(turn, lambda X, D, dow: F3(X, D, dow, rule="robin", k=k)), 8 * k, k=k)
                r("robin | single", filt(lambda X, D: message(X, D, "robin", k), "trusting", True), 8 * k, k=k)
            r("both | single", filt(both_msg), 2 * (8 + ix), k=2)
            r("both | complete", comp(bth or full, F_both), 2 * (8 + ix), k=2)
            for q in (1, 2, 3, 4):
                r("components", lambda X, D, dow: parts(X, D, dow, q), 8 * q, k=q)
            for b in (1, 2, 3, 4, 8):
                for ev in (1, 2, 3, 4, 6):
                    if (b, ev) != (8, 1):
                        r("all readings", lambda X, D, dow: vector(X, D, dow, b, ev, b < 8), b * N, ev, k=b)
        if mode == "bias":
            for bk in (MAIN,):
                for n, m_of in (("maximum", lambda X, D: message(X, D)), ("resting", lambda X, D: rest_msg(X, D))):
                    D1 = int(round(D * 0.7 / 24)) * 24
                    G = np.arange(0, 3.01, 0.25)
                    m1 = m_of(X[:D], D1)
                    m = m_of(X, D)
                    Y = X[D1:D]
                    T_ = X[D:]
                    A = {c: kalman_shift(X[:D], D1, dow, m1, c, bk)[0] for c in G}
                    er = {c: ((A[c] - Y) ** 2).mean() for c in G}
                    c = min(er, key=er.get)
                    M1 = np.zeros(Y.shape, bool)
                    M1[np.arange(len(Y)), m1[0][D1:, 0]] = True
                    M = np.zeros(T_.shape, bool)
                    M[np.arange(len(T_)), m[0][D:, 0]] = True
                    off = lambda P: np.where(
                        (~M1).sum(0) > 5, ((Y - P) * ~M1).sum(0) / np.maximum((~M1).sum(0), 1), 0.0
                    )
                    fin = lambda P, o: np.where(M, T_, P + o)
                    P0, b = kalman_shift(X, D, dow, m, 0.0, bk)
                    Pc, _ = kalman_shift(X, D, dow, m, c, bk)
                    B = monty(X, D, dow=dow, msg=m, comm=BANK[bk]["c"], **BANK[bk]["o"])
                    for v, P in (
                        ("ignored", P0),
                        ("expected excess", Pc),
                        ("offset of each sensor", fin(P0, off(A[0.0]))),
                        ("both corrections", fin(Pc, off(A[c]))),
                        ("silence", B.mean()),
                    ):
                        put(
                            **b0,
                            rule=n,
                            bank=bk,
                            v=v,
                            c=c,
                            all=np.sqrt(((P - T_) ** 2).mean()),
                            ref=np.sqrt(((b - T_) ** 2).mean()),
                        )
        if mode == "stress":
            q = json.load(open(f"{Cc}/truncated_constants_rest.json"))
            rng = np.random.default_rng(5000 + i)
            d = 7 * 24
            X = X[D - d :].copy()
            dow = (dow + (D - d) // 24) % 7
            D = d
            T = len(X)
            lift = 2.5 * X[:D].std(0).mean()
            bad = int(rng.integers(N))
            X0 = X.copy()
            X[D + int(rng.integers(0, (T - D) // 2)) :, bad] += lift
            good = np.arange(N) != bad
            H = np.ones((T, N), bool)
            H[D:] = rng.random((T - D, N)) >= 0.1
            ok = np.ones(T, bool)
            ok[D:] = rng.random(T - D) >= 0.1
            R = np.zeros((T, 1), int)
            hi = np.full((T, N), np.inf)
            last = np.full(N, -99)
            seen = np.full(N, -99)
            for t in range(T):
                r = t - last <= 2
                j = int(np.argmax(np.where(r | ~H[t], -np.inf, X[t])))
                R[t, 0] = j
                last[j] = t
                if ok[t]:
                    hi[t] = np.where(t - seen <= 2, np.inf, X[t, j])
                    seen[j] = t
            ms = (R, np.full((T, N), -np.inf), hi)
            z, M = gating.features(X, D, dow, "max", 1, ok=ok, msg=ms)
            F3(X, D, dow)
            z, M = gating.features(X, D, dow, "max", 1, ok=ok, msg=ms)
            res = {
                "MONTY": ensemble(full, z, M)[0],
                "balanced": M.mean(),
                **{n: P for n, (P, B) in base(X, D, dow, ms, ok).items()},
                "Truncated Kalman": monty(
                    X,
                    D,
                    dow=dow,
                    msg=ms,
                    ok=ok,
                    comm={**q["c"], **({"warps": WARPS} if q["warps"] else {})},
                    switch=False,
                    huber=0.0,
                    tau=0.0,
                    sweeps=1,
                ).mean(),
            }
            for n, P in res.items():
                put(
                    **b0,
                    m=n,
                    all=(
                        np.sqrt(((P - X)[:, good][D:] ** 2).mean())
                        if len(P) == T
                        else np.sqrt(((P - X[D:])[:, good] ** 2).mean())
                    ),
                    ref=np.sqrt(((M.b - X[D:])[:, good] ** 2).mean()),
                )
        print(i, e["net"], round(time.time() - t0, 1), flush=True)
