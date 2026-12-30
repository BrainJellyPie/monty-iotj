"""Trained gating networks and the mean of their outputs"""

from paths import CACHE
import sys, os, pickle, time, numpy as np, pandas as pd, torch
from gating import *

torch.set_num_threads(1)
Cc = CACHE


def load(f):
    z = torch.load(f)
    n = GatingNetwork(z["nf"], z["ng"], z["K"], z["d"], z["gate"], z["resid"])
    n.load_state_dict(z["sd"])
    n.eval()
    return n


def nets_of(tag, seeds=(0, 1, 2)):
    return [load(f"{Cc}/gate_{tag}_{s}.pt") for s in seeds if os.path.exists(f"{Cc}/gate_{tag}_{s}.pt")]


def ensemble(ns, f, M):
    o = [apply(n, f, M) for n in ns]
    m = np.mean([a[0] for a in o], 0)
    return (
        M.fix(m),
        np.sqrt(np.mean([a[1] ** 2 for a in o], 0) + np.var([a[0] for a in o], 0)),
        np.mean([a[2] for a in o], 0),
    )
