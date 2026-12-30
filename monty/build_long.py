"""Test periods with 180 days of operation: python build_long.py"""

import pickle, numpy as np, pandas as pd
from networks import *

pm = pickle.load(open(C + "/pm_cities.pkl", "rb"))
P = lambda d: pd.DataFrame(d, index=["x", "y"]).T
S = []
for i, (c, (sp, V, pos)) in enumerate(pm.items()):
    if sp == "test":
        S += make("PM2.5", c, "test", V, P(pos).loc[V.columns], 1, 7000 + i, days=180, nmin=10, tf=np.log1p, sdmin=0.15)
del pm
perm = np.random.default_rng(321).permutation(370)
E = electricity()
S += make(
    "Load",
    "Clients B",
    "test",
    E.iloc[:, np.sort(perm[185:])],
    None,
    4,
    7200,
    days=180,
    tf=load_factor(14),
    sdmin=0.02,
    start="2012-01-01",
)
pickle.dump(S, open(C + "/test_long.pkl", "wb"))
print([(e["net"], e["X"].shape) for e in S])
