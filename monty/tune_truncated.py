"""The truncated Kalman filter with constants of its own, chosen on the design periods for each rule: python tune_truncated.py <max|rest>"""

from paths import CACHE
import sys, os, json, pickle, numpy as np, pandas as pd
from core import *
from run_conditions import rest_msg

Cc = CACHE
rule = sys.argv[1]
DS = pickle.load(open(Cc + "/design.pkl", "rb"))
TS = pickle.load(open(Cc + "/test.pkl", "rb"))
rng = np.random.default_rng(11)
ch = lambda *a: a[rng.integers(len(a))]
un = lambda e: (np.asarray(e["X"], float), e["D"], pd.Timestamp(e["t0"]).dayofweek)
msg = lambda X, D: message(X, D) if rule == "max" else rest_msg(X, D)
O = dict(switch=False, huber=0.0, tau=0.0, sweeps=1)


def profile_error(e):
    X, D, dow = un(e)
    p = commission(X[:D], dow, ridge=0.1, shrink=0.1, eb=0.5, hetero=0.5)
    h, we = calendar(len(X), dow)
    return np.sqrt((((p["mu"] + p["prof"][we, h])[D:] - X[D:]) ** 2).mean())


def run(e, m, c, w, r):
    X, D, dow = un(e)
    B = monty(X, D, dow=dow, msg=m, comm={**c, **({"warps": WARPS} if w else {})}, **O)
    return np.sqrt(((B.mean() - X[D:]) ** 2).mean()) / r


MS = [msg(*un(e)[:2]) for e in DS]
RF = [profile_error(e) for e in DS]
R = []
base = (dict(ridge=0.1, shrink=0.1, eb=0.5, hetero=0.5, qinf=1.0, rho=0.985), False)
for q in range(45):
    c, w = (
        base
        if q == 0
        else (
            dict(
                ridge=ch(0.02, 0.05, 0.1, 0.15, 0.3, 0.6),
                shrink=ch(0.02, 0.05, 0.1, 0.2),
                eb=ch(0.0, 0.15, 0.3, 0.5, 1.0),
                hetero=ch(0.0, 0.5, 1.0),
                qinf=ch(0.7, 1.0, 1.4, 2.0),
                rho=ch(0.97, 0.985, 0.995),
            ),
            bool(ch(0, 1)),
        )
    )
    l = (
        pd.Series([np.log(run(e, m, c, w, r)) for e, m, r in zip(DS, MS, RF)])
        .groupby([e["domain"] for e in DS])
        .mean()
        .mean()
    )
    R.append((float(l), c, w))
    print(q, round(np.exp(l), 4), c, w, flush=True)
R.sort(key=lambda a: a[0])
_, c, w = R[0]
out = [
    dict(
        i=i,
        domain=e["domain"],
        net=e["net"],
        rel=float(run(e, msg(*un(e)[:2]), c, w, profile_error(e))),
        base=float(run(e, msg(*un(e)[:2]), *base, profile_error(e))),
    )
    for i, e in enumerate(TS)
]
json.dump(
    dict(rule=rule, c=c, warps=w, design=float(np.exp(R[0][0])), rows=out),
    open(f"{Cc}/truncated_constants_{rule}.json", "w"),
)
q = pd.DataFrame(out)
g = lambda k: np.exp(np.log(q[k]).groupby(q.domain).mean())
print(
    g("rel").round(3).to_dict(),
    round(float(np.exp(np.log(g("rel")).mean())), 4),
    "base",
    round(float(np.exp(np.log(g("base")).mean())), 4),
)
