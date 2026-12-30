"""Neural methods. Each network gets the same messages as MONTY, the upper bound of every sensor, the time, and the learned profile,
and is trained on the commissioning days with the messages that the same gateway would have sent. All are compact re-implementations.
"""

import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from core import commission, report, bounds, calendar, Belief


def mha(q, k, v, heads=4, bias=None):
    B, L, d = q.shape
    f = lambda x: x.view(x.shape[0], x.shape[1], heads, d // heads).transpose(1, 2)
    return F.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=bias).transpose(1, 2).reshape(B, L, d)


class Att(nn.Module):
    def __init__(s, d, heads=4, ff=2, p=0.1):
        super().__init__()
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.f = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(p), nn.Linear(ff * d, d))
        s.h = heads
        s.p = nn.Dropout(p)

    def forward(s, x, bias=None, kv=None):
        y = s.n1(x)
        z = y if kv is None else kv
        x = x + s.p(s.o(mha(s.q(y), s.k(z), s.v(z), s.h, bias)))
        return x + s.p(s.f(s.n2(x)))


class MLP(nn.Module):
    W = 4

    def __init__(s, N, G, A, d=96):
        super().__init__()
        s.m = nn.Sequential(
            nn.Linear(s.W * 3 * N + G, d), nn.SiLU(), nn.Dropout(0.1), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, N)
        )

    def forward(s, x, m, h, g):
        return s.m(torch.cat([x.flatten(1), m.flatten(1), h.flatten(1), g[:, -1]], 1))


class BRITS(nn.Module):  # recurrent imputation with its own estimate fed back
    W = 36
    seq = True

    def __init__(s, N, G, A, d=64):
        super().__init__()
        s.c = nn.GRUCell(3 * N + G, d)
        s.o = nn.Linear(d, N)
        s.f = nn.Linear(N, N)
        s.g = nn.Linear(N, d)
        s.z = nn.Linear(2 * N + G + d, N)
        s.d = d

    def forward(s, x, m, h, g):
        B, W, N = x.shape
        H = x.new_zeros(B, s.d)
        gap = x.new_zeros(B, N)
        out = []
        for t in range(W):
            H = H * torch.exp(-F.relu(s.g(gap / 12)))
            e = s.o(H)
            c = m[:, t] * x[:, t] + (1 - m[:, t]) * e
            y = s.f(c) + s.z(torch.cat([x[:, t], h[:, t], g[:, t], H], 1))
            c = m[:, t] * x[:, t] + (1 - m[:, t]) * y
            out.append(y)
            H = s.c(torch.cat([c, m[:, t], h[:, t], g[:, t]], 1), H)
            gap = (gap + 1) * (1 - m[:, t])
        return torch.stack(out, 1)


class SAITS(nn.Module):  # two masked self-attention blocks with a learned blend
    W = 36
    seq = True

    def __init__(s, N, G, A, d=64):
        super().__init__()
        s.e1, s.e2 = nn.Linear(3 * N + G, d), nn.Linear(3 * N + G, d)
        s.p = nn.Parameter(torch.randn(1, s.W, d) * 0.02)
        s.b1, s.b2 = nn.ModuleList([Att(d) for _ in range(2)]), nn.ModuleList([Att(d) for _ in range(2)])
        s.o1, s.o2 = nn.Linear(d, N), nn.Linear(d, N)
        s.w = nn.Linear(2 * d, N)

    def forward(s, x, m, h, g):
        W = x.shape[1]
        k = torch.ones(W, W, dtype=torch.bool).tril()
        a = s.e1(torch.cat([x, m, h, g], 2)) + s.p[:, :W]
        for b in s.b1:
            a = b(a, k)
        y1 = s.o1(a)
        c = m * x + (1 - m) * y1
        z = s.e2(torch.cat([c, m, h, g], 2)) + s.p[:, :W]
        for b in s.b2:
            z = b(z, k)
        y2 = s.o2(z)
        w = torch.sigmoid(s.w(torch.cat([a, z], 2)))
        return w * y1 + (1 - w) * y2


class ModernTCN(nn.Module):
    W = 36
    seq = True

    def __init__(s, N, G, A, d=64):
        super().__init__()
        s.e = nn.Linear(3 * N + G, d)
        s.c = nn.ModuleList([nn.Conv1d(d, d, 13, groups=d) for _ in range(3)])
        s.f = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
                for _ in range(3)
            ]
        )
        s.o = nn.Linear(d, N)

    def forward(s, x, m, h, g):
        a = s.e(torch.cat([x, m, h, g], 2))
        for c, f in zip(s.c, s.f):
            a = a + f(c(F.pad(a.transpose(1, 2), (12, 0))).transpose(1, 2))
        return s.o(a)


class TSMixer(nn.Module):
    W = 24

    def __init__(s, N, G, A, d=64):
        super().__init__()
        s.e = nn.Linear(3 * N + G, d)
        s.t = nn.ModuleList(
            [nn.Sequential(nn.Linear(s.W, s.W), nn.GELU(), nn.Dropout(0.1), nn.Linear(s.W, s.W)) for _ in range(2)]
        )
        s.v = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
                for _ in range(2)
            ]
        )
        s.o = nn.Linear(d, N)

    def forward(s, x, m, h, g):
        a = s.e(torch.cat([x, m, h, g], 2))
        for t, v in zip(s.t, s.v):
            a = a + t(a.transpose(1, 2)).transpose(1, 2)
            a = a + v(a)
        return s.o(a[:, -1])


class ITransformer(nn.Module):  # one token per sensor
    W = 24

    def __init__(s, N, G, A, d=64):
        super().__init__()
        s.e = nn.Linear(3 * s.W, d)
        s.g = nn.Linear(G, d)
        s.n = nn.Parameter(torch.randn(1, N, d) * 0.02)
        s.b = nn.ModuleList([Att(d) for _ in range(2)])
        s.o = nn.Linear(d, 1)

    def forward(s, x, m, h, g):
        a = s.e(torch.cat([x, m, h], 1).transpose(1, 2)) + s.n + s.g(g[:, -1])[:, None]
        for b in s.b:
            a = b(a)
        return s.o(a)[..., 0]


class GRIN(nn.Module):  # graph recurrent imputation on the commissioning graph
    W = 18
    seq = True
    BS = 16

    def __init__(s, N, G, A, d=24):
        super().__init__()
        s.A = nn.Parameter(A, requires_grad=False)
        s.n = nn.Parameter(torch.randn(N, 8) * 0.02)
        s.z, s.r = nn.Linear(3 + G + 8 + 2 * d + 1, 2 * d), nn.Linear(3 + G + 8 + 2 * d + 1, d)
        s.m = nn.Linear(3 + d, d)
        s.o1 = nn.Linear(d + 8 + G + 1, 1)
        s.o2 = nn.Sequential(nn.Linear(2 * d + 8 + G + 1, d), nn.SiLU(), nn.Linear(d, 1))
        s.d = d

    def forward(s, x, m, h, g):
        B, W, N = x.shape
        H = x.new_zeros(B, N, s.d)
        out = []
        ne = s.n.expand(B, -1, -1)
        for t in range(W):
            gg = g[:, t, None].expand(-1, N, -1)
            ht = h[:, t, :, None]
            e = s.o1(torch.cat([H, ne, gg, ht], 2))[..., 0]
            c = m[:, t] * x[:, t] + (1 - m[:, t]) * e
            ms = torch.einsum("nk,bkd->bnd", s.A, F.silu(s.m(torch.cat([c[..., None], m[:, t, :, None], ht, H], 2))))
            y = s.o2(torch.cat([H, ms, ne, gg, ht], 2))[..., 0] + e
            out.append(y)
            c = m[:, t] * x[:, t] + (1 - m[:, t]) * y
            u = torch.cat([c[..., None], m[:, t, :, None], ht, gg, ne, H, ms, e[..., None]], 2)
            r, z = torch.sigmoid(s.z(u)).chunk(2, 2)
            cand = torch.tanh(s.r(torch.cat([u[..., : -2 * s.d - 1], r * H, ms, e[..., None]], 2)))
            H = (1 - z) * H + z * cand
        return torch.stack(out, 1)


class ImputeFormer(nn.Module):  # projected temporal attention + embedded spatial attention
    W = 16
    BS = 16

    def __init__(s, N, G, A, d=32):
        super().__init__()
        s.e = nn.Linear(3 + G, d)
        s.n = nn.Parameter(torch.randn(1, N, 1, d) * 0.02)
        s.p = nn.Parameter(torch.randn(1, 1, s.W, d) * 0.02)
        L = 2
        s.pr = nn.ParameterList([nn.Parameter(torch.randn(1, 4, d) * 0.1) for _ in range(L)])
        s.t1, s.t2 = nn.ModuleList([Att(d, 2) for _ in range(L)]), nn.ModuleList([Att(d, 2) for _ in range(L)])
        s.q, s.k = nn.ModuleList([nn.Linear(d, d) for _ in range(L)]), nn.ModuleList(
            [nn.Linear(d, d) for _ in range(L)]
        )
        s.v = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(L)]
        )
        s.o = nn.Linear(d, 1)

    def forward(s, x, m, h, g):
        B, W, N = x.shape
        a = (
            s.e(
                torch.cat([x[..., None], m[..., None], h[..., None], g[:, :, None].expand(-1, -1, N, -1)], 3)
            ).transpose(1, 2)
            + s.n
            + s.p
        )
        d = a.shape[-1]
        for l in range(len(s.pr)):
            y = a.reshape(B * N, W, d)
            c = s.t1[l](s.pr[l].expand(B * N, -1, -1), kv=y)
            a = s.t2[l](y, kv=c).view(B, N, W, d)
            w = torch.softmax(torch.einsum("nd,kd->nk", s.q[l](s.n[0, :, 0]), s.k[l](s.n[0, :, 0])) / math.sqrt(d), 1)
            a = a + s.v[l](torch.einsum("nk,bkwd->bnwd", w, a))
        return s.o(a[:, :, -1])[..., 0]


class KITS(nn.Module):  # kriging graph network: silent sensors are virtual nodes
    W = 24

    def __init__(s, N, G, A, d=48):
        super().__init__()
        s.A = nn.Parameter(A, requires_grad=False)
        s.e = nn.Linear(3 * s.W + G, d)
        s.n = nn.Parameter(torch.randn(N, d) * 0.02)
        s.l = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(3)])
        s.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        s.o = nn.Linear(d, 1)

    def forward(s, x, m, h, g):
        N = x.shape[2]
        a = s.e(torch.cat([torch.cat([x, m, h], 1).transpose(1, 2), g[:, -1, None].expand(-1, N, -1)], 2)) + s.n
        Ad = torch.softmax(F.relu(s.n @ s.n.T), 1)
        for l, n in zip(s.l, s.ln):
            b = n(a)
            a = a + F.silu(
                l(torch.cat([b, torch.einsum("nk,bkd->bnd", s.A, b), torch.einsum("nk,bkd->bnd", Ad, b)], 2))
            )
        return s.o(a)[..., 0]


class CSDI(nn.Module):  # conditional diffusion over the last hours of the network
    W = 6
    K = 20
    BS = 16

    def __init__(s, N, G, A, d=32):
        super().__init__()
        s.e = nn.Linear(4 + G + 1, d)
        s.n = nn.Parameter(torch.randn(1, 1, N, d) * 0.02)
        s.p = nn.Parameter(torch.randn(1, s.W, 1, d) * 0.02)
        s.k = nn.Embedding(s.K, d)
        s.t, s.v = nn.ModuleList([Att(d, 2) for _ in range(2)]), nn.ModuleList([Att(d, 2) for _ in range(2)])
        s.o = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        b = torch.linspace(1e-2**0.5, 0.5**0.5, s.K) ** 2
        s.register_buffer("ab", torch.cumprod(1 - b, 0))
        s.register_buffer("be", b)

    def eps(s, xt, x, m, h, g, k):
        B, W, N = x.shape
        a = (
            s.e(
                torch.cat(
                    [
                        xt[..., None],
                        x[..., None],
                        m[..., None],
                        h[..., None],
                        g[:, :, None].expand(-1, -1, N, -1),
                        (h - xt)[..., None],
                    ],
                    3,
                )
            )
            + s.n
            + s.p
            + s.k(k)[:, None, None]
        )
        d = a.shape[-1]
        for t, v in zip(s.t, s.v):
            a = t(a.transpose(1, 2).reshape(B * N, W, d)).view(B, N, W, d).transpose(1, 2)
            a = v(a.reshape(B * W, N, d)).view(B, W, N, d)
        return s.o(a)[..., 0]

    def loss(s, x, m, h, g, y, w):
        k = torch.randint(0, s.K, (len(x),))
        e = torch.randn_like(y)
        ab = s.ab[k][:, None, None]
        p = s.eps(ab.sqrt() * y + (1 - ab).sqrt() * e, x, m, h, g, k)
        return (((p - e) * w) ** 2 * (1 - m)).mean()

    @torch.no_grad()
    def forward(s, x, m, h, g, S=2):
        acc = 0
        for _ in range(S):
            z = torch.randn_like(x)
            for k in range(s.K - 1, -1, -4):  # deterministic sampler, every fourth step
                ab = s.ab[k]
                pb = s.ab[k - 4] if k >= 4 else z.new_tensor(1.0)
                e = s.eps(z, x, m, h, g, torch.full((len(x),), k))
                x0 = ((z - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-6, 6)
                z = pb.sqrt() * x0 + (1 - pb).sqrt() * e
            acc = acc + z[:, -1]
        return acc / S


class NotMIWAE(nn.Module):  # deep latent model with an explicit selection model for the report
    W = 6
    L = 8

    def __init__(s, N, G, A, d=64):
        super().__init__()
        s.q = nn.Sequential(nn.Linear(s.W * 3 * N + G, d), nn.SiLU(), nn.Linear(d, 2 * s.L))
        s.p = nn.Sequential(nn.Linear(s.L + G, d), nn.SiLU(), nn.Linear(d, N))
        s.ls = nn.Parameter(torch.zeros(N) - 0.5)
        s.b = nn.Parameter(torch.tensor(1.0))

    def parts(s, x, m, h, g, K):
        a = s.q(torch.cat([x.flatten(1), m.flatten(1), h.flatten(1), g[:, -1]], 1))
        mu, lv = a[:, : s.L], a[:, s.L :].clamp(-6, 3)
        z = mu + torch.randn(K, *mu.shape) * (lv / 2).exp()
        xm = s.p(torch.cat([z, g[:, -1].expand(K, -1, -1)], 2))
        return z, mu, lv, xm

    def loss(s, x, m, h, g, y, w):
        z, mu, lv, xm = s.parts(x, m, h, g, 1)
        xm = xm[0]
        rec = 0.5 * ((y[:, -1] - xm) / s.ls.exp()) ** 2 + s.ls
        kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1)
        gap = F.softplus(s.b) * 4 * (h[:, -1] - xm)
        sel = -(F.logsigmoid(gap) * (1 - m[:, -1])).sum(1)
        return (rec * w.expand_as(rec)).mean() + 0.2 * kl.mean() / x.shape[2] + 0.1 * sel.mean() / x.shape[2]

    @torch.no_grad()
    def forward(s, x, m, h, g, K=64):
        z, mu, lv, xm = s.parts(x, m, h, g, K)
        sd = s.ls.exp()
        lp = (
            (-0.5 * ((x[:, -1] - xm) / sd) ** 2 * m[:, -1]).sum(2)
            - 0.5 * (z**2).sum(2)
            + 0.5 * ((z - mu) ** 2 / lv.exp()).sum(2)
            + 0.5 * lv.sum(1)
        )
        a = (h[:, -1] - xm) / sd
        lp = lp + (torch.special.log_ndtr(a) * (1 - m[:, -1])).sum(2)
        w = torch.softmax(lp, 0)[..., None]
        ph = torch.exp(-0.5 * a.clamp(-30, 30) ** 2 - 0.919 - torch.special.log_ndtr(a.clamp(-30, 30)))
        return (w * (xm - sd * ph.clamp(max=60))).sum(0)


NETS = {
    "MLP": MLP,
    "BRITS": BRITS,
    "SAITS": SAITS,
    "ModernTCN": ModernTCN,
    "TSMixer": TSMixer,
    "iTransformer": ITransformer,
    "GRIN": GRIN,
    "ImputeFormer": ImputeFormer,
    "KITS": KITS,
    "CSDI": CSDI,
    "not-MIWAE": NotMIWAE,
}


def tensors(X, D, dow, rule="max", k=1, R=None, ok=None, comm={}):
    p = commission(X[:D], dow, **comm)
    T, N = X.shape
    R = report(X, X[:D].mean(0), X[:D].std(0) + 1e-6, rule, k) if R is None else R
    ok = np.ones(T, bool) if ok is None else ok
    lo, hi = bounds(X, R, ok, X[:D].mean(0), X[:D].std(0) + 1e-6, rule)
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    Z = np.clip((X - b) / s, -8, 8)
    M = np.zeros((T, N))
    np.put_along_axis(M, R, 1.0, 1)
    M[~ok] = 0
    H = np.clip((np.where(np.isfinite(hi), hi, b + 8 * s) - b) / s, -4, 8)
    mm, ms = X[:D].max(1).mean(), X[:D].max(1).std() + 1e-6
    g = np.c_[
        np.where(ok, np.clip((X[np.arange(T), R[:, 0]] - mm) / ms, -6, 6), 0),
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        we,
    ]
    w = s / np.sqrt((s[:D] ** 2).mean())
    A = np.corrcoef(Z[:D].T) - 2 * np.eye(N)
    K = min(8, N - 1)
    th = np.sort(A, 1)[:, -K][:, None]
    A = np.where(A >= th, np.maximum(A, 0.01), 0)
    A = A / A.sum(1, keepdims=True)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    B = Belief(p, D, T, R, lo, hi, X)
    B.ok = ok[D:]
    return dict(x=t(Z * M), m=t(M), h=t(H), g=t(g), y=t(Z), w=t(w), A=t(A)), B, b, s


def train_eval(X, D, dow, kind, iters=500, seed=0, lr=3e-3, batch=32, patience=6, tv=None, **kw):
    """fit on the first 80 % of commissioning, stop on the last 20 %, then read the operating phase causally"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t, B, b, s = tv or tensors(X, D, dow, **kw)
    T, N = X.shape
    C = NETS[kind]
    net = C(N, t["g"].shape[1], t["A"])
    W = C.W
    seq = getattr(C, "seq", False)
    batch = getattr(C, "BS", batch)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters + 1, pct_start=0.15)
    D1 = int(D * 0.8)
    win = lambda i: [torch.stack([t[q][a - W + 1 : a + 1] for a in i]) for q in ("x", "m", "h", "g", "y", "w")]

    def pred(ix, bs=256):
        net.eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(ix), bs):
                x, m, h, g, _, _ = win(ix[a : a + bs])
                o = net(x, m, h, g)
                out.append(o[:, -1] if o.dim() == 3 else o)
        net.train()
        return torch.cat(out)

    va = np.arange(D1, D, 3 if kind == "CSDI" else 1)
    best = (1e9, None)
    bad = 0
    ev = 40 if kind != "CSDI" else 100
    for it in range(iters):
        x, m, h, g, y, w = win(np.random.randint(W - 1, D1, batch))
        if hasattr(net, "loss"):
            l = net.loss(x, m, h, g, y, w if kind == "CSDI" else w[:, -1])
        else:
            o = net(x, m, h, g)
            if seq:
                q = W // 3
                l = (((o - y) * w * (1 - m))[:, q:] ** 2).mean()
            else:
                l = (((o - y[:, -1]) * w[:, -1] * (1 - m[:, -1])) ** 2).mean()
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if (it + 1) % ev == 0:
            v = (((pred(va) - t["y"][va]) * t["w"][va] * (1 - t["m"][va])) ** 2).mean().item()
            if v < best[0]:
                best = (v, {q: a.clone() for q, a in net.state_dict().items()})
                bad = 0
                train_eval.best_it = it + 1
            else:
                bad += 1
            train_eval.last_it = it + 1
            if bad >= patience:
                break
    net.load_state_dict(best[1])
    P = pred(np.arange(D, T)).numpy().astype(float) * s[D:] + b[D:]
    return P, B, best[0]
