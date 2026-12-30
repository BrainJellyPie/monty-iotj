"""Lost messages under the resting rule when the receiver knows resting sensors only from the messages that arrived: python run_loss.py <design|test> <worker> <workers>"""

import sys, os, json, pickle, numpy as np, pandas as pd, torch
from conditions_lib import *
from run_conditions import rest_msg, base


def known(X, R, ok, h=2, mode="open"):
    """upper bounds that the receiver can derive; mode 'open' bounds each sensor that is not known to rest, 'careful' uses no bound for h hours after a lost message"""
    T, N = X.shape
    hi = np.full((T, N), np.inf)
    last = np.full(N, -(10**6))
    gap = -(10**6)
    for t in range(T):
        if not ok[t]:
            gap = t
            continue
        r = t - last <= h
        j = R[t]
        hi[t] = np.where(r, np.inf, X[t, j].min())
        last[j] = t
        if mode == "careful" and t - gap <= h:
            hi[t] = np.inf
    return R, np.full((T, N), -np.inf), hi


if __name__ == "__main__":
    part, w, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    E = pickle.load(open(Cc + ("/design_sub.pkl" if part == "design" else "/test_sub.pkl"), "rb"))
    fo = open(f"{Cc}/loss_{part}_{w}.jsonl", "w")
    for i, e in list(enumerate(E))[w::W]:
        X, D = np.asarray(e["X"], float), e["D"]
        dow = pd.Timestamp(e["t0"]).dayofweek
        T = len(X)
        R0 = rest_msg(X, D)[0]
        for q in (0.1, 0.2, 0.3, 0.5):
            ok = np.ones(T, bool)
            ok[D:] = np.random.default_rng(1000 + i).random(T - D) > q
            if part == "design":
                res = {mo: steady(X, D, dow, True, msg=known(X, R0, ok, mode=mo), ok=ok) for mo in ("open", "careful")}
            else:
                m = known(X, R0, ok, mode="open")
                res = base(X, D, dow, m, ok)
            for n, (P, B) in res.items():
                fo.write(
                    json.dumps(
                        dict(
                            study="loss",
                            x=q,
                            m=n,
                            i=i,
                            domain=e["domain"],
                            net=e["net"],
                            **{a: float(b) for a, b in met(P, B, X, D).items()},
                        )
                    )
                    + "\n"
                )
        fo.flush()
