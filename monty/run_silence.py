"""Silence ignored by single filters, and the error of the highest reading for all rules: python run_silence.py
The filter that ignores the silence is chosen for each rule in the design periods."""

from paths import CACHE
import pickle, numpy as np, pandas as pd
from core import *
from gating import BANK


def free(m):
    return m[0], np.full(m[1].shape, -np.inf), np.full(m[1].shape, np.inf)


def unpack(e):
    return np.asarray(e["X"], float), e["D"], pd.Timestamp(e["t0"]).dayofweek


def ignored(E, choice=None):
    out = []
    for i, e in enumerate(E):
        X, D, dow = unpack(e)
        T = X[D:]
        for r, rule in (("max | ignored", "max"), ("rest2 | ignored", "rest")):
            for n in ("steady", "trusting", "wary"):
                if choice and choice[r] != n:
                    continue
                b = BANK[n]
                B = monty(
                    X, D, msg=free(message(X, D, rule, hold=2)), rule=rule, dow=dow, comm=b["c"], trunc=False, **b["o"]
                )
                P = B.mean()
                ref = np.sqrt(((B.b - T) ** 2).mean())
                out.append(
                    dict(
                        i=i,
                        domain=e["domain"],
                        net=e["net"],
                        cfg=f"{r} # {n}",
                        rel=np.sqrt(((P - T) ** 2).mean()) / ref,
                        maxerr=np.sqrt(((P.max(1) - T.max(1)) ** 2).mean()) / ref,
                    )
                )
    return pd.DataFrame(out)


d = ignored(pickle.load(open(CACHE + "/design.pkl", "rb")))
g = np.exp(np.log(d.rel).groupby([d.cfg, d.domain]).mean().unstack().mean(axis=1))
choice = {
    r: min(("steady", "trusting", "wary"), key=lambda n: g[f"{r} # {n}"]) for r in ("max | ignored", "rest2 | ignored")
}
print(choice)
E = pickle.load(open(CACHE + "/test.pkl", "rb"))
ignored(E, choice).to_csv(CACHE + "/silence_ignored.csv", index=False)
out = []
RULES = {
    "max | ignored": ("max", 2, "wary", True),
    "max | read": ("max", 2, "steady", False),
    "rest2 | ignored": ("rest", 2, "steady", True),
    **{f"rest{h} | read": ("rest", h, "steady", False) for h in (1, 2, 3, 6, 12, 24)},
}
for i, e in enumerate(
    E
):  # the mean error of the highest reading is corrected with the last days of the commissioning phase
    X, D, dow = unpack(e)
    T = X[D:]
    D1 = int(round(D * 0.7 / 24)) * 24
    for n, (rule, h, q, ignore) in RULES.items():

        def read(X_, D_):
            m = message(X_, D_, rule, hold=h)
            m = free(m) if ignore else m
            return monty(X_, D_, msg=m, rule=rule, dow=dow, comm=BANK[q]["c"], trunc=not ignore, **BANK[q]["o"])

        B = read(X, D)
        P = B.mean()
        Q = read(X[:D], D1).mean()
        off = (X[D1:D].max(1) - Q.max(1)).mean()
        er = P.max(1) - T.max(1)
        ref = np.sqrt(((B.b - T) ** 2).mean())
        out.append(
            dict(
                i=i,
                domain=e["domain"],
                m=n,
                rel=np.sqrt(((P - T) ** 2).mean()) / ref,
                mxc=np.sqrt(((er + off * (np.abs(er) > 1e-9)) ** 2).mean()) / ref,
            )
        )
    print(i, e["net"], flush=True)
pd.DataFrame(out).to_csv(CACHE + "/highest_error.csv", index=False)
