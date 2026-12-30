"""Training of a gating network: python train_gating.py <name of the inputs> <name of the network> <steps> <seed> [excluded domain]
Variable MODE: message = without the six estimators, keepXY = only the estimators X and Y, time = without the periods of power that overlap a test period
"""

from paths import CACHE
import sys, pickle, torch
from gating import *

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
F_ = pickle.load(open(f"{CACHE}/inputs_{sys.argv[1]}.pkl", "rb"))
ex = sys.argv[5] if len(sys.argv) > 5 else "-"
mode = os.environ.get("MODE", "")
F_ = [f for f in F_ if f["domain"] != ex]
if mode == "message":
    F_ = [message_only(f) for f in F_]
if mode.startswith("keep"):
    ke = [int(a) for a in mode[4:]]

    def keep(e):
        f = e["f"].copy()
        f[..., [a for a in range(6) if a not in ke]] = 0
        return {**e, "f": f, "P": e["P"][..., ke]}

    F_ = [keep(f) for f in F_]
if mode == "time":
    import pandas as pd

    Cc = CACHE
    iv = lambda e: (pd.Timestamp(e["t0"]), pd.Timestamp(e["t0"]) + pd.Timedelta(hours=len(e["X"])))
    te = [iv(e) for e in pickle.load(open(Cc + "/test.pkl", "rb")) if e["domain"] == "Load"]
    tr = [iv(e) for e in pickle.load(open(Cc + "/pretrain.pkl", "rb"))]
    F_ = [f for f, (a, b) in zip(F_, tr) if f["domain"] != "Load" or not any(a < d and b > c for c, d in te)]
    print("periods", len(F_), sum(f["domain"] == "Load" for f in F_), flush=True)
g, r, d = True, True, 48  # weights and correction are learned, 48 hidden units
net = fit(F_, [f["domain"] for f in F_], iters=int(sys.argv[3]), seed=int(sys.argv[4]), gate=g, resid=r, d=d, log=100)
torch.save(
    dict(
        sd=net.state_dict(),
        nf=F_[0]["f"].shape[2],
        ng=F_[0]["g"].shape[1],
        K=F_[0]["P"].shape[2],
        d=d,
        gate=g,
        resid=r,
        mode=mode,
    ),
    f"{CACHE}/gate_{sys.argv[2]}.pt",
)
