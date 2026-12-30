"""Neural methods that are trained on the 401 periods of the design networks before they are adapted to a test network: python run_pretrained.py <method> <steps> [width]
The free vector of each sensor is replaced by a linear map of its commissioning statistics, which makes one model applicable to networks of any size.
"""

from paths import CACHE
import sys, os, pickle, time, copy, numpy as np, pandas as pd, torch, torch.nn as nn
import nets
from core import *
from run_compared import tensors_msg

torch.set_num_threads(1)
Cc = CACHE
SH = dict(GRIN=lambda n: n, KITS=lambda n: n, iTransformer=lambda n: n[None], ImputeFormer=lambda n: n[None, :, None])


def stats(X, D):
    A = X[:D]
    N = A.shape[1]
    sd = A.std(0) + 1e-6
    Z = (A - A.mean(0)) / sd
    com = Z.mean(1)
    return torch.tensor(
        np.c_[
            np.log(sd / np.median(sd)),
            np.bincount(A.argmax(1), minlength=N) / D * 3,
            (Z * com[:, None]).mean(0) / (com.std() + 1e-6),
            (Z[24:] * Z[:-24]).mean(0),
            (A.mean(0) - A.mean()) / (A.mean(0).std() + 1e-6),
        ],
        dtype=torch.float32,
    )


class Shared(nn.Module):
    """an architecture of nets.py whose graph and sensor vectors are set for each network"""

    def __init__(s, kind, G, width=None):
        super().__init__()
        C = nets.NETS[kind]
        s.kind = kind
        s.net = C(8, G, torch.eye(8), **({"d": width} if width else {}))
        d = s.net.n.shape[-1]
        del s.net.n
        s.sn = nn.Linear(5, d)
        if hasattr(s.net, "A"):
            del s.net.A
        s.W, s.seq = C.W, getattr(C, "seq", False)

    def forward(s, t, i):
        s.net.n = SH[s.kind](s.sn(t["S"]))
        s.net.A = t["A"]
        W = s.W
        x, m, h, g = (torch.stack([t[q][a - W + 1 : a + 1] for a in i]) for q in ("x", "m", "h", "g"))
        return s.net(x, m, h, g)

    def err(s, t, i):
        o = s(t, i)
        W = s.W
        if s.seq:
            q = W // 3
            y, w, m = (torch.stack([t[c][a - W + 1 + q : a + 1] for a in i]) for c in ("y", "w", "m"))
            o = o[:, q:]
        else:
            y, w, m = (t[c][i] for c in ("y", "w", "m"))
        return (((o - y) * w * (1 - m)) ** 2).mean() / t["ref"]

    @torch.no_grad()
    def pred(s, t, a, b, bs=256):
        s.eval()
        o = []
        for c in range(a, b, bs):
            z = s(t, np.arange(c, min(c + bs, b)))
            o.append(z[:, -1] if z.dim() == 3 else z)
        s.train()
        return torch.cat(o)


def load(e):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    t, B, b, s = tensors_msg(X, D, dow, message(X, D, "rest"))
    t["S"] = stats(X, D)
    t["ref"] = max(float((((t["y"]) * t["w"]) ** 2).mean()), 1e-4)
    return t, B, b, s, D, len(X)


if __name__ == "__main__":
    kind, steps, width = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None
    tag = f"{kind}{width}s0" if width else kind
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    t0 = time.time()
    E = pickle.load(open(Cc + "/pretrain.pkl", "rb"))
    F = []
    dom = [e["domain"] for e in E]
    for e in E:
        t = load(e)
        F.append((t[0], t[5]))
    print("data", len(F), round(time.time() - t0), flush=True)
    net = Shared(kind, F[0][0]["g"].shape[1], width)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps + 1, pct_start=0.1)
    ix = {q: [i for i, d in enumerate(dom) if d == q] for q in sorted(set(dom))}
    bs = 16
    acc = []
    for it in range(steps):
        t, T = F[int(rng.choice(ix[list(ix)[it % len(ix)]]))]
        l = net.err(t, rng.integers(net.W - 1, T, bs))
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        acc.append(float(l) ** 0.5)
        if (it + 1) % 500 == 0:
            print(it + 1, round(np.mean(acc[-500:]), 4), round(time.time() - t0), flush=True)
    del F
    base = copy.deepcopy(net.state_dict())
    torch.save(base, f"{Cc}/pre_{tag}.pt")
    out = Cc + ("/neural_wide" if width else "/neural_pretrained")
    os.makedirs(out, exist_ok=True)
    for i, e in enumerate(pickle.load(open(Cc + "/test.pkl", "rb"))):
        t, B, b, s, D, T = load(e)
        net.load_state_dict(base)
        f = lambda: B.fix(net.pred(t, D, T).numpy().astype(float) * s[D:] + b[D:])
        P0 = f()
        D1 = int(D * 0.8)
        val = lambda: float((((net.pred(t, D1, D) - t["y"][D1:D]) * t["w"][D1:D] * (1 - t["m"][D1:D])) ** 2).mean())
        best = (val(), base)
        opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-2)
        bad = 0
        r2 = np.random.default_rng(i)
        for it in range(300):
            l = net.err(t, r2.integers(net.W - 1, D1, bs))
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if (it + 1) % 30 == 0:
                v = val()
                bad = 0 if v < best[0] else bad + 1
                if v < best[0]:
                    best = (v, copy.deepcopy(net.state_dict()))
                if bad >= 4:
                    break
        net.load_state_dict(best[1])
        np.savez_compressed(f"{out}/{i:03d}_{tag}.npz", P0=P0.astype("f4"), P=f().astype("f4"))
    print("done", round(time.time() - t0))
