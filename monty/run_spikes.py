"""Isolated spikes: in a random share of all operating hours, a sensor reads too high for one hour: python run_spikes.py <worker> <workers>"""

import sys, os, json, pickle, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble
from run_conditions import base, rest_msg

torch.set_num_threads(1)
w, W = int(sys.argv[1]), int(sys.argv[2])
full = nets_of("main")
q = json.load(open(f"{Cc}/truncated_constants_rest.json"))
fo = open(f"{Cc}/spikes_{w}.jsonl", "w")
for i, e in list(enumerate(pickle.load(open(Cc + "/test_sub.pkl", "rb"))))[w::W]:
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
        f, M = F3(Y, D, dow)
        m = rest_msg(Y, D)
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
