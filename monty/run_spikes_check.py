"""Isolated wrong values if the gateway omits a sensor whose reading has just increased by more than in any hour of the commissioning phase: python run_spikes_check.py"""

import json, pickle, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble
from run_conditions import base

torch.set_num_threads(1)
full = nets_of("main")
q = json.load(open(f"{Cc}/truncated_constants_rest.json"))
fo = open(f"{Cc}/spikes_check_0.jsonl", "w")


def check_msg(X, D, h=2):
    T, N = X.shape
    J = np.diff(X[:D], axis=0).max(0)
    R = np.zeros((T, 1), int)
    hi = np.full((T, N), np.inf)
    last = np.full(N, -99)
    n = 0
    for t in range(T):
        r = t - last <= h
        e = np.ones(N, bool) if t == 0 else X[t] - X[t - 1] <= J
        ok = ~r & e
        ok = ok if ok.any() else ~r
        j = int(np.argmax(np.where(ok, X[t], -np.inf)))
        R[t, 0] = j
        last[j] = t
        hi[t] = np.where(r, np.inf, X[t, j])
        n += (~r & ~e).any()
    return R, np.full((T, N), -np.inf), hi


for i, e in enumerate(pickle.load(open(Cc + "/test_sub.pkl", "rb"))):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    T, N = X.shape
    sd = X[:D].std(0).mean()
    b0 = dict(i=i, domain=e["domain"], net=e["net"])
    for p in (0.0, 0.005, 0.01, 0.02):
        rng = np.random.default_rng(7000 + i)
        S = np.zeros((T, N), bool)
        S[D:] = rng.random((T - D, N)) < p
        Y = X + S * 4 * sd
        m = check_msg(Y, D)
        F3(Y, D, dow)
        f, M = gating.features(Y, D, dow, "max", 1, msg=m)
        R = {
            "MONTY": ensemble(full, f, M)[0],
            "Single filter": M.mean(),
            "Truncated Kalman": monty(
                Y,
                D,
                dow=dow,
                msg=m,
                comm={**q["c"], **({"warps": WARPS} if q["warps"] else {})},
                switch=False,
                huber=0.0,
                tau=0.0,
                sweeps=1,
            ).mean(),
            **{n: P for n, (P, B) in base(Y, D, dow, m).items() if n != "Truncated Kalman"},
        }
        for n, P in R.items():
            u = ~S[D:]
            fo.write(
                json.dumps(
                    dict(
                        **b0,
                        x=p,
                        m=n,
                        named=float((S[np.arange(D, T), m[0][D:, 0]]).mean()),
                        all=float(np.sqrt((((P - X[D:]) ** 2)[u]).mean())),
                        ref=float(np.sqrt((((M.b - X[D:]) ** 2)[u]).mean())),
                    )
                )
                + "\n"
            )
    fo.flush()
print("done")
