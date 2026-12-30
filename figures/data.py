"""Loaders shared by the evaluation, the figures, and the tables"""

import os, sys, json, pickle, numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "monty"))
from paths import CACHE, RESULTS

C, RES = CACHE, RESULTS
TS = pickle.load(open(C + "/test.pkl", "rb"))


def ep(i):
    e = TS[i]
    z = np.load(f"{C}/classical_maximum/{i:03d}.npz")
    X = np.asarray(e["X"], float)
    return e, z, X[e["D"] :]


def ceil(P, T, M):
    return np.where(M, T, np.minimum(P, T.max(1)[:, None]))


def jl(f):
    return pd.read_json(f, lines=True)


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


ORDER = ["PM2.5", "Temperature", "Hospital", "Traffic", "Load"]
