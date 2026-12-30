"""Six estimators and the gating network. Four filters trust the messages to different degrees; the gating network, one small network
shared by all sensors and trained once on other sensor networks, weights the estimates of each sensor and hour, corrects them, and sets the interval.
"""

from paths import FILTERS
import sys, os, json, time, pickle, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from core import *
from sklearn.ensemble import ExtraTreesRegressor

COMMON = dict()
BANK = json.load(open(FILTERS))  # chosen on the design networks
for q in BANK.values():
    if q["c"].get("warps") == "on":
        q["c"]["warps"] = WARPS
    else:
        q["c"].pop("warps", None)
MAIN = list(BANK)[0]


def reputation(sur, R, ok, N, memo=0.97):
    L = len(sur)
    rp = np.ones(N)
    la = np.zeros(N)
    age = np.full(N, 200.0)
    A = np.zeros((L, N, 3))
    win = np.zeros((L, N))
    j = R[:, 0]
    for t in range(L):
        la *= 0.97
        age += 1
        if ok[t]:
            rp[j[t]] = memo * rp[j[t]] + (1 - memo) * min(sur[t] ** 2, 100.0)
            la[j[t]] = np.clip(sur[t], -8, 8)
            age[R[t]] = 0
            win[t, R[t]] = 1
        A[t] = np.c_[np.log(rp), la / 3, np.log1p(age) / 5]
    c = np.cumsum(np.r_[np.zeros((1, N)), win], 0)
    t = np.arange(1, L + 1)
    a = np.maximum(t - 168, 0)
    return A, (c[t] - c[a]) / (t - a)[:, None]


def recall_inputs(X, D, R, ok, dow):
    """inputs of the regression: named sensor, its reading, time, and the last messages"""
    T, N = X.shape
    mx = X[:D].max(1)
    q = lambda i: (X[np.arange(T), R[:, i]] - mx.mean()) / (mx.std() + 1e-6)
    a = pd.Series(np.where(ok, q(0), np.nan)).ffill().fillna(0).values
    O = np.zeros((T, N))
    np.put_along_axis(O, R, 1.0, 1)
    O[~ok] = np.nan
    O = pd.DataFrame(O).ffill().fillna(0).values
    h, we = calendar(T, dow)
    lag = lambda A, k: np.concatenate([np.repeat(A[:1], k, 0), A[:-k]])
    c = np.cumsum(np.r_[0, a])
    t = np.arange(1, T + 1)
    roll = lambda w: (c[t] - c[np.maximum(t - w, 0)]) / (t - np.maximum(t - w, 0))
    return np.c_[
        a,
        q(R.shape[1] - 1) if R.shape[1] > 1 else a,
        O,
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        we,
        lag(a, 1),
        lag(a, 2),
        lag(a, 3),
        lag(O, 1),
        roll(6),
        roll(24),
    ]


def recall(X, D0, D, R, ok, dow, b, s, trees=120):
    """regression on past hours of the commissioning phase with similar messages; fitted on [0, D0), applied to [D, T)"""
    q = recall_inputs(X, D0, R, ok, dow)
    m = ExtraTreesRegressor(trees, min_samples_leaf=3, max_features=0.4, random_state=0, n_jobs=1).fit(
        q[:D0], ((X - b) / s)[:D0]
    )
    return m.predict(q[D:])


def frame(X, D, dow, c):
    p = commission(X[:D], dow, **c)
    h, we = calendar(len(X), dow)
    return p["mu"] + p["prof"][we, h], p["s"][h]


def replay(X, D, dow, rule, k):
    """error of each estimator in the last 30 % of the commissioning phase, for which only the messages are used"""
    D1 = int(round(D * 0.7 / 24)) * 24
    r = []
    for q in BANK.values():
        B = monty(X[:D], D1, rule, k, dow=dow, comm=q["c"], **COMMON, **q["o"])
        r.append(np.sqrt(((B.mean() - X[D1:D])[~B.M] ** 2).mean()))
    e = X[:D]
    R, lo, hi = message(e, D1, rule, k)
    b, s = frame(e, D1, dow, BANK[MAIN]["c"])
    y = recall(e, D1, D1, R, np.ones(D, bool), dow, b, s, 60)
    r.append(np.sqrt(((B.fix(b[D1:] + s[D1:] * y) - X[D1:D])[~B.M] ** 2).mean()))
    B0 = np.sqrt(((B.fix(B.b) - X[D1:D])[~B.M] ** 2).mean())
    return np.log((np.array(r + [B0]) + 1e-9) / (B0 + 1e-9))


def features(X, D, dow, rule="max", k=1, ok=None, trunc=True, msg=None):
    T, N = X.shape
    ok = np.ones(T, bool) if ok is None else ok
    msg = msg or message(X, D, rule, k, ok)
    R = msg[0]
    k = R.shape[1]
    BB = []
    for n, q in BANK.items():
        BB.append(monty(X, D, rule, k, ok=ok, dow=dow, msg=msg, comm=q["c"], **{**COMMON, **q["o"], "trunc": trunc}))
    M = BB[0]
    b, s = M.b, M.sc
    y = lambda x: (x - b) / s
    f = (lambda B: B.mean()) if trunc else (lambda B: np.where(B.M & B.ok[:, None], B.xr, B.raw(B.m)))
    b_, s_ = frame(X, D, dow, BANK[MAIN]["c"])
    rc = recall(X, D, D, R, ok, dow, b_, s_) if trunc else np.zeros_like(b)
    P = np.stack(
        [y(f(B)) for B in BB]
        + [y(M.fix(b + s * rc)) if trunc else np.where(M.M & M.ok[:, None], y(M.xr), 0)]
        + [y(M.fix(b)) if trunc else np.where(M.M & M.ok[:, None], y(M.xr), 0)],
        2,
    )
    sd = np.sqrt(M.v)
    cap = y(np.where(np.isfinite(M.hi), M.hi, b + 9 * s)) if trunc else np.full_like(b, 9.0)
    rep, win = reputation(M.sur, M.R, M.ok, N)
    A = X[:D]
    share = np.bincount(np.argmax(A, 1), minlength=N) / D
    Z = (A - A.mean(0)) / (A.std(0) + 1e-6)
    com = Z.mean(1)
    mk = M.M & M.ok[:, None]
    L = T - D
    stat = np.c_[
        np.log(M.p["sd"] / np.median(M.p["sd"])),
        share * 3,
        (Z * com[:, None]).mean(0) / (com.std() + 1e-6),
        (Z[24:] * Z[:-24]).mean(0),
        (A.mean(0) - A.mean()) / (A.mean(0).std() + 1e-6),
    ]
    sens = np.concatenate(
        [
            np.clip(P, -6, 6) / 2,
            np.log(sd + 0.02)[..., None],
            P.std(2, keepdims=True),
            np.clip(cap, -4, 6)[..., None] / 3,
            np.clip((cap - P[..., 0]) / (sd + 0.05), 0, 8)[..., None] / 4,
            mk[..., None],
            np.where(mk, np.clip(y(M.xr), -6, 6), 0)[..., None] / 2,
            rep,
            (win - share)[..., None] * 3,
            np.clip(y(M.raw(M.pm)), -6, 6)[..., None] / 2,
            np.clip(M.ev, -6, 6)[..., None] / 2,
            np.where(np.isfinite(M.lo), np.clip(y(np.where(np.isfinite(M.lo), M.lo, b)), -4, 8), -4)[..., None] / 4,
            np.broadcast_to(stat, (L, N, 5)),
        ],
        2,
    )
    h = np.arange(D, T)
    mx = A.max(1)
    ev = (
        np.stack(
            [
                pd.Series(np.where(B.ok, np.minimum(np.abs(B.sur), 10), np.nan))
                .ewm(halflife=36, ignore_na=True)
                .mean()
                .fillna(1)
                .values
                for B in BB
            ],
            1,
        )
        / 3
    )
    rs = np.clip(replay(X, D, dow, rule, k), -2, 2) if trunc else np.zeros(len(BB) + 2)
    top = X[np.arange(D, T), M.R[:, 0]]
    glob = np.c_[
        np.where(M.ok, np.clip(M.sur, -8, 8), 0) / 3,
        np.where(M.ok, np.clip((top - mx.mean()) / (mx.std() + 1e-6), -6, 6), 0) / 2,
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        calendar(T, dow)[1][D:],
        np.full(L, np.log(N / 25)),
        np.log((h - D) / 24 + 1) / 3,
        np.full(L, np.log(k + 0.0) / 2),
        ~np.isfinite(M.hi).all(1) & M.ok,
        ~M.ok,
        np.full(L, np.log(D / 336)),
        ev,
        np.broadcast_to(rs, (L, len(rs))),
    ]
    return (
        dict(
            P=P.astype("f4"),
            sd=sd.astype("f4"),
            cap=cap.astype("f4"),
            rep=mk,
            f=sens.astype("f4"),
            g=glob.astype("f4"),
            y=y(M.xr).astype("f4"),
            w=(s / np.sqrt((s**2).mean())).astype("f4"),
        ),
        M,
    )


def message_only(e):
    """the same network without the six estimators: its inputs are the message, the upper bounds, the time, and the statistics of the commissioning phase"""
    K = e["P"].shape[2]
    f = e["f"].copy()
    g = e["g"].copy()
    z = np.zeros_like(e["P"][..., 0])
    f[..., :K] = 0
    f[..., [K, K + 1, K + 3, K + 6, K + 7, K + 10, K + 11]] = 0
    g[..., 0] = 0
    g[..., 11:] = 0
    return {**e, "f": f, "g": g, "P": e["P"][..., -1:], "sd": np.where(e["rep"], 0, 1).astype(e["sd"].dtype)}


def drop(e, i):
    """estimators without number i"""
    keep = [k for k in range(e["P"].shape[2]) if k != i]
    f = e["f"].copy()
    f[..., i] = 0
    return {**e, "f": f, "P": e["P"][..., keep]}


class GatingNetwork(nn.Module):
    def __init__(s, nf, ng, K, d=48, gate=True, resid=True):
        super().__init__()
        s.K, s.gate, s.resid = K, gate, resid
        s.e = nn.Sequential(nn.Linear(nf + ng, d), nn.SiLU(), nn.Linear(d, d))
        s.m1 = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        s.g = nn.GRU(d, d, batch_first=True)
        s.m2 = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        s.o = nn.Linear(d, K + 2)
        nn.init.zeros_(s.o.weight)
        nn.init.zeros_(s.o.bias)
        s.o.bias.data[0] = 2.0

    def mix(s, net, h, mk, rp):
        c = (h * mk[..., None]).sum(2, keepdim=True) / mk.sum(2)[..., None, None].clamp(min=1)
        r = (h * rp[..., None]).sum(2, keepdim=True) / rp.sum(2)[..., None, None].clamp(min=1)
        return h + net(torch.cat([h, c.expand_as(h), r.expand_as(h)], 3))

    def forward(s, f, g, P, sd, cap, rp, mk, h0=None):
        B, L, N, _ = f.shape
        h = s.e(torch.cat([f, g[:, :, None].expand(-1, -1, N, -1)], 3))
        h = s.mix(s.m1, h, mk, rp)
        d = h.shape[-1]
        q, hn = s.g(h.transpose(1, 2).reshape(B * N, L, d), h0)
        h = h + q.view(B, N, L, d).transpose(1, 2)
        h = s.mix(s.m2, h, mk, rp)
        o = s.o(h)
        w = torch.softmax(o[..., : s.K], -1) if s.gate else F.one_hot(torch.zeros_like(o[..., 0]).long(), s.K).float()
        y = (w * P).sum(-1) + (o[..., s.K] * (sd + 0.1) if s.resid else 0.0)
        y = torch.minimum(y, cap)
        return y, torch.exp(o[..., s.K + 1].clamp(-3, 3)) * (sd + 0.05), w, hn


def crps(y, sd, t):
    z = (t - y) / sd
    return sd * (z * torch.erf(z / 2**0.5) + 2 * torch.exp(-z * z / 2) / (2 * np.pi) ** 0.5 - 1 / np.pi**0.5)


def fit(FE, doms, iters=2500, L=96, burn=16, bs=8, lr=2.5e-3, seed=0, d=48, gate=True, resid=True, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K = FE[0]["P"].shape[2]
    net = GatingNetwork(FE[0]["f"].shape[2], FE[0]["g"].shape[1], K, d, gate, resid)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters + 1, pct_start=0.1)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    ref = [max(float((((e["y"]) * e["w"])[~e["rep"]] ** 2).mean()), 1e-4) for e in FE]
    u = sorted(set(doms))
    ix = {q: [i for i, x in enumerate(doms) if x == q] for q in u}
    t0 = time.time()
    acc = []
    for it in range(iters):
        ch = [int(rng.choice(ix[u[(it * bs + b) % len(u)]])) for b in range(bs)]
        Nm = max(FE[i]["y"].shape[1] for i in ch)
        z = {k: torch.zeros(bs, L, Nm, *FE[0][k].shape[2:]) for k in ("P", "sd", "cap", "rep", "f", "y", "w")}
        G = torch.zeros(bs, L, FE[0]["g"].shape[1])
        mk = torch.zeros(bs, L, Nm)
        for b, i in enumerate(ch):
            e = FE[i]
            n = e["y"].shape[1]
            a = int(rng.integers(0, len(e["y"]) - L)) if rng.random() > 0.1 else 0
            pm = rng.permutation(n)
            mk[b, :, :n] = 1
            G[b] = torch.from_numpy(e["g"][a : a + L].astype("f4"))
            for k in z:
                z[k][b, :, :n] = torch.from_numpy(e[k][a : a + L][:, pm].astype("f4"))
        y, sd, w, _ = net(z["f"], G, z["P"], z["sd"], z["cap"], z["rep"], mk)
        m = mk * (1 - z["rep"])
        m[:, :burn] = 0
        r = torch.tensor([ref[i] for i in ch])[:, None, None]
        e2 = ((y - z["y"]) * z["w"]) ** 2 * m
        den = m.sum((1, 2)).clamp(min=1)
        mse = e2.sum((1, 2)) / den / r[:, 0, 0]
        cs = (crps(y.detach() * 0.5 + y * 0.5, sd, z["y"]) * z["w"] * m).sum((1, 2)) / den / r[:, 0, 0].sqrt()
        l = (mse + 1e-3).sqrt().mean() + 0.5 * cs.mean()
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        acc.append(float((mse.detach() + 1e-9).sqrt().mean()))
        with torch.no_grad():
            a = min(0.998, (it + 1) / (it + 10))
            for k, v in net.state_dict().items():
                ema[k].mul_(a).add_(v, alpha=1 - a)
        if log and (it + 1) % log == 0:
            print(it + 1, round(float(np.mean(acc[-log:])), 4), round(time.time() - t0), flush=True)
    net.load_state_dict(ema)
    net.eval()
    return net


@torch.no_grad()
def apply(net, e, M):
    """estimates, interval scale (raw units), and weights of the estimators for one network"""
    t = lambda a: torch.from_numpy(a.astype("f4"))[None]
    y, sd, w, _ = net(
        t(e["f"]), t(e["g"]), t(e["P"]), t(e["sd"]), t(e["cap"]), t(e["rep"]), torch.ones(1, *e["y"].shape)
    )
    y, sd = y[0].numpy().astype(float), sd[0].numpy().astype(float)
    return M.fix(M.b + M.sc * y), sd * M.sc, w[0].numpy()
