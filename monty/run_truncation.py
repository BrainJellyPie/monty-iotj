"""Accuracy of the truncation against long Gibbs chains, with each sensor truncated alone as a control: python run_truncation.py"""

from paths import CACHE
import os, json, numpy as np
from core import *
from core import _ep, _tn
from gibbs import gibbs

rng = np.random.default_rng(11)
res = []
for r in range(200):
    N = int(rng.choice([8, 15, 30]))
    rho = rng.uniform(0.2, 0.95)
    A = rng.normal(size=(N, N))
    S = rho * np.ones((N, N)) + (1 - rho) * np.eye(N)
    D = np.diag(rng.uniform(0.5, 1.5, N))
    P = D @ (0.8 * S + 0.2 * np.corrcoef(A)) @ D
    mu = rng.normal(size=N) * 0.6
    x = rng.multivariate_normal(mu, P)
    j = int(np.argmax(x))
    m = x[j]
    c = P[:, j] / P[j, j]
    mc_ = mu + c * (m - mu[j])
    Pc = P - np.outer(c, P[j])
    k = np.arange(N) != j
    Pk = (Pc[np.ix_(k, k)] + Pc[np.ix_(k, k)].T) / 2 + 1e-9 * np.eye(N - 1)
    mk = mc_[k]
    hi = np.full(N - 1, m)
    z = np.zeros(N - 1, bool)
    lo = np.full(N - 1, -1e18)
    a, B = mk.copy(), Pk.copy()
    _ep(a, B, N - 1, False, lo, hi, z, 3)
    a1, B1 = mk.copy(), Pk.copy()
    _ep(a1, B1, N - 1, False, lo, hi, z, 1)
    al = np.array([_tn(mk[q], Pk[q, q], -1e18, m)[0] for q in range(N - 1)])
    g, Cg, bm = gibbs(Pk, mk, hi, z, 40000, 2000, r)
    s = np.sqrt(np.diag(Cg))
    d = lambda v: float(np.abs((v - g) / s).mean())
    res.append(
        dict(
            N=N,
            ep=d(a),
            one=d(a1),
            alone=d(al),
            clip=d(np.minimum(mk, m)),
            none=d(mk),
            mce=float((bm.std(0) / np.sqrt(len(bm)) / s).mean()),
        )
    )
json.dump(res, open(CACHE + "/truncation.json", "w"))
print({k: round(float(np.median([q[k] for q in res])), 4) for k in res[0]})
