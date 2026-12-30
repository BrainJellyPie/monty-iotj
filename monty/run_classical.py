"""Classical methods and the balanced filter with the messages of the maximum rule: python run_classical.py <worker> <workers>"""

from paths import CACHE
import sys, os, pickle, numpy as np, pandas as pd
import classic
from gating import *

w, W = int(sys.argv[1]), int(sys.argv[2])
out = CACHE + "/classical_maximum"
os.makedirs(out, exist_ok=True)
S = BANK[MAIN]
for i, e in list(enumerate(pickle.load(open(CACHE + "/test.pkl", "rb"))))[w::W]:
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    M = monty(X, D, dow=dow, comm=S["c"], **S["o"])
    o, _ = classic.classic(X, D, dow)
    np.savez_compressed(
        f"{out}/{i:03d}.npz", rep=M.M, steady=M.mean().astype("f4"), **{"c_" + n: P.astype("f4") for n, P in o.items()}
    )
    print(i, e["net"], flush=True)
