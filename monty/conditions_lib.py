"""Single filter and error measures for the operating conditions"""

from paths import CACHE
import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from gating import *

torch.set_num_threads(1)
Cc = CACHE
S_ = BANK["steady"]


def met(P, B, X, D, idx=None):
    T = X[D:]
    e = P - T
    mk = B.M & B.ok[:, None]
    c = np.ones(X.shape[1], bool) if idx is None else idx
    r = float(np.sqrt((((B.b - T) ** 2)[:, c]).mean()))
    m = ~mk[:, c]
    return dict(
        all=np.sqrt((e[:, c] ** 2).mean()),
        un=np.sqrt((e[:, c][m] ** 2).mean()),
        bias=e[:, c].mean(),
        ref=r,
        common=np.sqrt((e[:, c].mean(1) ** 2).mean()),
    )


def steady(X, D, dow, silence=True, **k):
    B = monty(X, D, dow=dow, comm=S_["c"], trunc=silence, **{**S_["o"], **k})
    return (B.mean() if silence else np.where(B.M & B.ok[:, None], B.xr, B.raw(B.m))), B
