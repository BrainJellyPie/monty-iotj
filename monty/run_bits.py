"""MONTY with reported values of 8 and 6 bits: python run_bits.py"""

import json, pickle, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble

torch.set_num_threads(1)
full = nets_of("main")
fo = open(Cc + "/bits_0.jsonl", "w")
for i, e in enumerate(pickle.load(open(Cc + "/test.pkl", "rb"))):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    T = X[D:]
    a, c = X[:D].min(), X[:D].max()
    lo, w = a - 0.5 * (c - a), 2.5 * (c - a)
    for bits in (
        8,
        6,
    ):  # rounded upward, so that a value remains an upper bound; the range contains half of the commissioning range below and one above
        g = w / 2**bits
        Y = X.copy()
        q = lo + g * np.clip(np.ceil((X[D:] - lo) / g), 1, 2**bits)
        Y[D:] = q + 1e-9 * (X[D:] - a)
        f, M = F3(Y, D, dow)
        P = ensemble(full, f, M)[0]
        sat = float((X[D:][M.M] > lo + w).mean() + (X[D:][M.M] < lo).mean())
        fo.write(
            json.dumps(
                dict(
                    i=i,
                    domain=e["domain"],
                    bits=bits,
                    sat=sat,
                    all=float(np.sqrt(((np.where(M.M, Y[D:] - g / 2, P) - T) ** 2).mean())),
                    ref=float(np.sqrt(((M.b - T) ** 2).mean())),
                )
            )
            + "\n"
        )
fo.close()
