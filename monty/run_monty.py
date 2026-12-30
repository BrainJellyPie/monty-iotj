"""MONTY and the complete receivers for other messages: python run_monty.py <const|main|more|cond|fault|heard|size|grow|long> <worker> <workers>"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble
from run_conditions import base, rest_msg, steady
from run_choice import rest_exc

torch.set_num_threads(1)
mode, w, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
full = nets_of("main") if mode != "const" else []
fo = open(f"{Cc}/monty_{mode}_{w}.jsonl", "w")


def put(**k):
    fo.write(json.dumps({a: (float(b) if isinstance(b, (np.floating, float)) else b) for a, b in k.items()}) + "\n")
    fo.flush()


def met(P, X, D, b, M=None, idx=None):
    T = X[D:]
    c = np.ones(X.shape[1], bool) if idx is None else idx
    r = np.sqrt((((b - T) ** 2)[:, c]).mean())
    q = np.where(M, T, P) if M is not None else P
    return dict(
        all=np.sqrt(((q - T)[:, c] ** 2).mean()), ref=r, mx=np.sqrt(((q[:, c].max(1) - T[:, c].max(1)) ** 2).mean())
    )


def ours(X, D, dow, msg=None, **k):
    f, M = F3(X, D, dow, **k)
    if msg is not None:
        f, M = gating.features(X, D, dow, "max", msg[0].shape[1], msg=msg)
    return ensemble(full, f, M), M, f


def load(f):
    return pickle.load(open(f"{Cc}/{f}.pkl", "rb"))


def info(i, e):
    return dict(i=i, domain=e["domain"], net=e["net"], N=int(np.asarray(e["X"]).shape[1]))


def unpack(e):
    return np.asarray(e["X"], float), e["D"], pd.Timestamp(e["t0"]).dayofweek


if mode == "const":  # fixed weights of the six estimators, chosen on the design periods
    A = []
    E = load("design_sub")
    for e in E:
        X, D, dow = unpack(e)
        f, M = F3(X, D, dow)
        d = (f["P"] - f["y"][..., None]) * f["w"][..., None]
        d = np.where(f["rep"][..., None], 0, d).reshape(-1, 6).astype(float)
        A.append((e["domain"], d.T @ d / len(d), ((f["P"][..., -1] - f["y"]) * f["w"])[~f["rep"]].std() ** 2))
    q = torch.zeros(6, requires_grad=True)
    o = torch.optim.Adam([q], 0.05)
    dm = sorted({a[0] for a in A})
    C2 = [(a[0], torch.tensor(a[1] / a[2])) for a in A]
    for _ in range(600):
        v = torch.softmax(q, 0).double()
        l = sum(torch.stack([(0.5 * torch.log(v @ c @ v)) for d, c in C2 if d == k]).mean() for k in dm)
        o.zero_grad()
        l.backward()
        o.step()
    json.dump(torch.softmax(q, 0).tolist(), open(Cc + "/const.json", "w"))
    print(torch.softmax(q, 0).tolist())
if mode == "main":
    E = load("test")
    out = Cc + "/monty_test"
    os.makedirs(out, exist_ok=True)
    cw = np.array(json.load(open(Cc + "/const.json")))
    one = {k: nets_of(k, (0,)) for k in ("open", "turn", "score", "message")}

    def factor(X, D, dow):
        D1 = int(round(D * 0.7 / 24)) * 24
        f, M = F3(X[:D], D1, dow)
        m, s, _ = ensemble(full, f, M)
        r = (np.abs(X[D1:D] - m) / s)[~M.M]
        return float(np.clip(0.5 + 0.5 * np.quantile(r, 0.9) / 1.645, 0.7, 2.0))

    for i, e in list(enumerate(E))[w::W]:
        X, D, dow = unpack(e)
        b0 = info(i, e)
        (m, s, g), M, f = ours(X, D, dow)
        b = M.b
        R = {"MONTY": m, "balanced": M.mean()}
        y = lambda z: M.fix(M.b + M.sc * z)
        for k, n in enumerate(full):
            R[f"seed {k}"] = ensemble([n], f, M)[0]
        nt = lambda n, f: [
            a[0].numpy()
            for a in n(
                *(torch.from_numpy(f[a].astype("f4"))[None] for a in ("f", "g", "P", "sd", "cap", "rep")),
                torch.ones(1, *f["y"].shape),
            )[:3]
        ]
        with torch.no_grad():
            o = [nt(n, f) for n in full]
        pw = np.mean([(a[2] * f["P"]).sum(2) for a in o], 0)
        R["weights only"] = y(pw)
        R["correction only"] = y(f["P"][..., 0] + np.mean([a[0] - (a[2] * f["P"]).sum(2) for a in o], 0))
        R["equal weights"] = y(f["P"].mean(2))
        R["constant weights"] = y(f["P"] @ cw)
        for k, n in enumerate(("balanced", "high trust", "low trust", "no memory", "past hours", "profile")):
            R["only " + n] = y(f["P"][..., k])
        R["message only"] = ensemble(one["message"], message_only(f), M)[0]
        f2, M2 = F3(X, D, dow, free=True)
        R["silence ignored"] = ensemble(one["open"], f2, M2)[0]
        R["balanced, silence ignored"] = M2.mean()
        f3, M3 = F3(X, D, dow, rule="robin")
        R["in turn"] = ensemble(one["turn"], f3, M3)[0]
        R["in turn, balanced"] = M3.mean()
        f4, M4 = score(X, D, dow)
        R["score"] = (
            ensemble(one["score"], f4, M4)[0]
            if f4["f"].shape[2] == one["score"][0].e[0].in_features - f4["g"].shape[1]
            else M4.b
        )
        R["score, balanced"] = M4.b + M4.sc * f4["P"][..., 0]
        (mm, sm, gm_), Mm, fm = ours(X, D, dow, rule="max")
        R["MONTY, maximum rule"] = mm
        R["balanced, maximum rule"] = Mm.mean()
        ms = rest_exc(X, D, 2, 0.5)
        (mx, _, _), Mx, _ = ours(X, D, dow, msg=ms)
        R["MONTY, exception"] = mx
        top = X[D:].argmax(1)
        put(
            **b0,
            v="hit",
            rest=(M.R[:, 0] == top).mean(),
            exc=(ms[0][D:, 0] == top).mean(),
            top2=float(np.sort(Mm.M.mean(0))[-2:].sum()),
        )
        (m6, _, _), M6, _ = ours(X, D, dow, h=6)
        R["MONTY, rest 6"] = m6
        for n, P in R.items():
            put(**b0, v=n, **met(P, X, D, b))
        np.savez_compressed(
            f"{out}/{i:03d}.npz",
            P=m.astype("f4"),
            sd=s.astype("f4"),
            w=g.astype("f4"),
            rep=M.M,
            hi=M.hi.astype("f4"),
            sur=M.sur,
            cal=factor(X, D, dow),
            steady=M.mean().astype("f4"),
            Pmax=mm.astype("f4"),
            wmax=gm_.astype("f4"),
            turn=R["in turn"].astype("f4"),
            score=R["score"].astype("f4"),
        )
        print(i, e["net"], flush=True)
if mode == "cond":
    tn = nets_of("turn", (0,))
    for i, e in list(enumerate(load("test_sub")))[w::W]:
        X, D, dow = unpack(e)
        b0 = info(i, e)
        T = len(X)
        for k in (1, 2, 3, 5):
            (m, _, _), M, _ = ours(X, D, dow, k=k)
            put(study="k", x=k, m="MONTY", **b0, **met(m, X, D, M.b))
            f, M = F3(X, D, dow, rule="robin", k=k)
            put(study="k", x=k, m="in turn", **b0, **met(ensemble(tn, f, M)[0], X, D, M.b))
            put(study="k", x=k, m="in turn, balanced", **b0, **met(M.mean(), X, D, M.b))
        for q in (0.1, 0.2, 0.3, 0.5):
            ok = np.ones(T, bool)
            ok[D:] = np.random.default_rng(1000 + i).random(T - D) > q
            (m, _, _), M, _ = ours(X, D, dow, ok=ok)
            put(study="loss", x=q, m="MONTY", **b0, **met(m, X, D, M.b))
        for d in (3, 5, 7, 10):
            Y, Dd, dd = X[D - d * 24 :], d * 24, (dow + 14 - d) % 7
            (m, _, _), M, _ = ours(Y, Dd, dd)
            put(study="days", x=d, m="MONTY", **b0, **met(m, Y, Dd, M.b))
        print(i, e["net"], flush=True)
if mode == "fault":
    for i, e in list(enumerate(load("test_sub")))[w::W]:
        X, D, dow = unpack(e)
        b0 = info(i, e)
        T, N = X.shape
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
                if kind == "high":
                    (m, _, _), M, _ = ours(Y, D, dow, rule="max")
                    put(study="maximum rule", x=q, h=0, m="MONTY, maximum rule", **b0, **met(m, Y, D, M.b, idx=good))
                for h in ((2, 6) if kind == "high" else (2,)):
                    (m, _, _), M, _ = ours(Y, D, dow, h=h)
                    put(study=kind, x=q, h=h, m="MONTY", **b0, **met(m, Y, D, M.b, idx=good))
                    if kind != "high":
                        for n, (P, B) in base(Y, D, dow, rest_msg(Y, D, h)).items():
                            put(study=kind, x=q, h=h, m=n, **b0, **met(P, Y, D, M.b, idx=good))
        print(i, e["net"], flush=True)
if mode == "heard":
    for i, e in list(enumerate(load("test_sub")))[w::W]:
        X, D, dow = unpack(e)
        b0 = info(i, e)
        T, N = X.shape
        for kind, q in (
            [("none", 0.0)] + [("hour", a) for a in (0.05, 0.1, 0.2, 0.3)] + [("day", a) for a in (0.05, 0.1, 0.2, 0.3)]
        ):
            rng = np.random.default_rng(3000 + i)
            H = np.ones((T, N), bool)
            if kind == "hour":
                H[D:] = rng.random((T - D, N)) >= q
            if kind == "day":
                L = (T - D) // 24
                z = rng.random((L, N)) < q
                H[D:] = ~np.repeat(z, 24, 0)
            R = np.zeros((T, 1), int)
            hi = np.full((T, N), np.inf)
            last = np.full(N, -99)
            for t in range(T):
                r = t - last <= 2
                j = int(np.argmax(np.where(r | ~H[t], -np.inf, X[t])))
                R[t, 0] = j
                hi[t] = np.where(r, np.inf, X[t, j])
                last[j] = t
            ms = (R, np.full((T, N), -np.inf), hi)
            (m, _, _), M, _ = ours(X, D, dow, msg=ms)
            put(study=kind, x=q, m="MONTY", **b0, **met(m, X, D, M.b))
            put(study=kind, x=q, m="balanced", **b0, **met(M.mean(), X, D, M.b))
            for n, (P, B) in base(X, D, dow, ms).items():
                put(study=kind, x=q, m=n, **b0, **met(P, X, D, M.b))
        print(i, e["net"], flush=True)
if mode == "size":
    hours = lambda n: max(2, round(n / 15))
    for i, e in list(enumerate(load("test_size")))[w::W]:
        X, D, dow = unpack(e)
        o = np.random.default_rng(3000 + i).permutation(X.shape[1])
        tn = nets_of("turn", (0,))
        for n in (10, 20, 40, 80, 160):
            if n > X.shape[1]:
                break
            Z = X[:, o[:n]]
            (m, _, _), M, _ = ours(Z, D, dow, h=hours(n))
            put(i=i, net=e["net"], n=n, m="MONTY", h=hours(n), **met(m, Z, D, M.b))
            f, M = F3(Z, D, dow, rule="robin")
            put(i=i, net=e["net"], n=n, m="in turn", **met(ensemble(tn, f, M)[0], Z, D, M.b))
            print(i, n, flush=True)
if mode == "more":  # rule x silence, network mean, gating networks without the tested domain, quantized readings
    import gating_inputs

    os.environ["SUMMARY"] = "pc"
    op = nets_of("open", (0,))
    mn = nets_of("mean", (0,))
    LD = {
        "PM2.5": "exPM2",
        "Temperature": "exTemperature",
        "Hospital": "exTemperature",
        "Traffic": "exTraffic",
        "Load": "exLoad",
    }
    ex = {k: nets_of(v, (0,)) for k, v in LD.items()}
    for i, e in list(enumerate(load("test")))[w::W]:
        X, D, dow = unpack(e)
        b0 = info(i, e)
        T, N = X.shape
        f, M = F3(X, D, dow, rule="max", free=True)
        put(**b0, v="maximum rule, silence ignored", **met(ensemble(op, f, M)[0], X, D, M.b))
        f, M = F3(X, D, dow)
        put(**b0, v="other domains", **met(ensemble(ex[e["domain"]], f, M)[0], X, D, M.b))
        put(**b0, v="seed 0", **met(ensemble(full[:1], f, M)[0], X, D, M.b))
        gating_inputs.SUM = "mean"
        f, M = score(X, D, dow)
        gating_inputs.SUM = "pc"
        put(**b0, v="mean", **met(ensemble(mn, f, M)[0], X, D, M.b))
        put(**b0, v="mean, balanced", **met(M.b + M.sc * f["P"][..., 0], X, D, M.b))
        for bits in (
            8,
            6,
            4,
        ):  # readings rounded upward on a uniform grid over twice the range of the commissioning phase, which keeps the bound valid
            a, c = X[:D].min(), X[:D].max()
            g = 2 * (c - a) / 2**bits
            Y = X.copy()
            Y[D:] = np.ceil((X[D:] - a) / g) * g + a
            Y[D:] += 1e-9 * (X[D:] - a)
            (m, _, _), M, _ = ours(Y, D, dow)
            R_ = np.zeros_like(M.M)
            q = np.where(M.M, Y[D:] - g / 2, m)
            put(**b0, v=f"{bits} bits", **met(q, X, D, M.b))
        print(i, e["net"], flush=True)
if mode == "grow":  # one reading per hour for every 20 sensors
    tn = nets_of("turn", (0,))
    for i, e in list(enumerate(load("test_size")))[w::W]:
        X, D, dow = unpack(e)
        o = np.random.default_rng(3000 + i).permutation(X.shape[1])
        for n in (20, 40, 80, 160):
            if n > X.shape[1]:
                break
            Z = X[:, o[:n]]
            k = n // 20
            f, M = F3(Z, D, dow, k=k)
            b0 = dict(i=i, net=e["net"], n=n, k=k)
            put(**b0, m="MONTY", **met(ensemble(full, f, M)[0], Z, D, M.b))
            put(**b0, m="MONTY, one net", **met(ensemble(full[:1], f, M)[0], Z, D, M.b))
            put(**b0, m="balanced", **met(M.mean(), Z, D, M.b))
            P, _ = steady(
                Z, D, dow, True, msg=rest_msg(Z, D, 2, k), k=k, ok=np.ones(len(Z), bool), huber=0.0, tau=0.0, sweeps=1
            )
            put(**b0, m="Truncated Kalman", **met(P, Z, D, M.b))
            f, M = F3(Z, D, dow, rule="robin", k=k)
            put(**b0, m="in turn", **met(ensemble(tn, f, M)[0], Z, D, M.b))
            put(**b0, m="in turn, high trust", **met(M.b + M.sc * f["P"][..., 1], Z, D, M.b))
            print(i, n, flush=True)
if mode == "long":
    for i, e in list(enumerate(load("test_long")))[w::W]:
        X, D, dow = unpack(e)
        b0 = info(i, e)
        (m, _, _), M, _ = ours(X, D, dow)
        R = {"MONTY": m, "balanced": M.mean(), **{n: P for n, (P, B) in base(X, D, dow, rest_msg(X, D)).items()}}
        T = X[D:]
        for n, P in R.items():
            for a in range(0, len(T) - 1, 24 * 30):
                s = slice(a, a + 24 * 30)
                put(
                    **b0,
                    m=n,
                    month=a // 720 + 1,
                    all=np.sqrt(((P[s] - T[s]) ** 2).mean()),
                    ref=np.sqrt(((M.b[s] - T[s]) ** 2).mean()),
                )
        print(i, e["net"], flush=True)
