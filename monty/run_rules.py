"""Reporting rules with single filters. The filter of each rule is chosen on the design networks and then applied to the test networks: python run_rules.py"""

from paths import CACHE
import os, pickle, numpy as np, pandas as pd, gating
from core import *

C = CACHE
bank = {n: gating.BANK[n] for n in ("steady", "trusting", "wary")}
RU = (
    {f"{r} | {n}": (r, 0, s) for r in ("max", "min", "odd") for n, s in (("ignored", False), ("read", True))}
    | {"random": ("random", 0, False), "robin": ("robin", 0, False)}
    | {f"rest{h} | read": ("rest", h, True) for h in (1, 2, 3, 6, 12, 24)}
    | {"rest2 | ignored": ("rest", 2, False)}
)


def go(eps, choice=None):
    out = []
    for i, e in enumerate(eps):
        X, D = np.asarray(e["X"], float), e["D"]
        dow = pd.Timestamp(e["t0"]).dayofweek
        T = X[D:]
        t2 = np.argmax(T, 1)
        for r, (rule, h, sil) in RU.items():
            for n, q in bank.items():
                if choice and choice[r] != n:
                    continue
                B = monty(
                    X, D, msg=message(X, D, rule, hold=h or 2), rule=rule, dow=dow, comm=q["c"], trunc=sil, **q["o"]
                )
                P = B.mean() if sil else np.where(B.M, B.xr, B.raw(B.m))
                ref = np.sqrt(((B.b - T) ** 2).mean())
                out.append(
                    dict(
                        i=i,
                        domain=e["domain"],
                        net=e["net"],
                        cfg=f"{r} # {n}",
                        rel=np.sqrt(((P - T) ** 2).mean()) / ref,
                        maxerr=np.sqrt(((P.max(1) - T.max(1)) ** 2).mean()) / ref,
                        maxbias=(P.max(1) - T.max(1)).mean() / ref,
                        top=(np.argmax(P, 1) == t2).mean(),
                    )
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    d = go(pickle.load(open(C + "/design.pkl", "rb")))
    d.to_csv(C + "/rules_design.csv", index=False)
    g = np.exp(np.log(d.rel).groupby([d.cfg, d.domain]).mean().unstack().mean(axis=1))
    choice = {r: min(bank, key=lambda n: g[f"{r} # {n}"]) for r in RU}
    choice |= {
        r: choice["rest2 | read"] for r in RU if r.startswith("rest") and r.endswith("read")
    }  # one filter for all resting times: that of the chosen time, 2 h
    t = go(pickle.load(open(C + "/test.pkl", "rb")), choice)
    t.to_csv(C + "/rules_test.csv", index=False)
