"""Training periods for the message with the highest sensor and the highest sensor that does not rest: python inputs_both.py"""

import pickle, time, numpy as np, pandas as pd
from run_messages import *

E = pickle.load(open(Cc + "/pretrain.pkl", "rb"))
rng = np.random.default_rng(7)
F = []
t = time.time()
for i, e in enumerate(E):
    X, D, ok = np.asarray(e["X"], float), e["D"], None
    dow = pd.Timestamp(e["t0"]).dayofweek
    u = rng.random(2)
    h = int(rng.choice([1, 2, 2, 2, 3, 6]))
    if u[0] > 0.85:
        ok = np.ones(len(X), bool)
        ok[D:] = rng.random(len(X) - D) > rng.uniform(0.05, 0.4)
    if u[1] > 0.85:
        c = int(rng.choice([4, 7, 10])) * 24
        X = X[D - c :]
        dow = (dow + (D - c) // 24) % 7
        D = c
        ok = None if ok is None else ok[-len(X) :]
    f, _ = F_both(X, D, dow, h, ok)
    f = {q: (v.astype("f2") if v.dtype == np.float32 else v) for q, v in f.items()}
    f["domain"], f["net"] = e["domain"], e["net"]
    F.append(f)
    if i % 100 == 0:
        print(i, round(time.time() - t), flush=True)
pickle.dump(F, open(Cc + "/inputs_both.pkl", "wb"), protocol=4)
print("done", len(F), round(time.time() - t))
