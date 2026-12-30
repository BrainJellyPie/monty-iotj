"""Neural methods with the messages of the maximum rule: python run_neural.py <periods> <out folder> <worker> <workers> [methods] [steps] [seed]
The variable PERIODS selects single periods by their numbers"""

from paths import CACHE
import sys, os, pickle, time, json, numpy as np, pandas as pd, torch
import nets

torch.set_num_threads(1)
src, out, w, W = f"{CACHE}/{sys.argv[1]}.pkl", f"{CACHE}/{sys.argv[2]}", int(sys.argv[3]), int(sys.argv[4])
kinds = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "all" else list(nets.NETS)
iters = int(sys.argv[6]) if len(sys.argv) > 6 else 500
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
os.makedirs(out, exist_ok=True)
E = pickle.load(open(src, "rb"))
O = ([int(a) for a in os.environ["PERIODS"].split(",")] if "PERIODS" in os.environ else list(range(len(E))))[w::W]
for i in O:
    e = E[i]
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    tv = None
    for k in kinds:
        f = f"{out}/{i:03d}_{k}_{seed}.npz"
        if os.path.exists(f):
            continue
        tv = tv or nets.tensors(X, D, dow)
        t = time.time()
        P, B, v = nets.train_eval(X, D, dow, k, iters=iters, seed=seed, tv=tv)
        M = B.M
        T = X[D:]
        r = lambda Q: float(np.sqrt(((Q - T)[~M] ** 2).mean()))
        np.savez_compressed(f, P=P.astype("float32"), rmse=r(P), ceil=r(B.fix(P)), sec=time.time() - t, val=v)
        print(i, e["net"], k, round(r(P), 3), round(r(B.fix(P)), 3), round(time.time() - t, 1), flush=True)
