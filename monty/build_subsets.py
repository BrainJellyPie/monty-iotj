"""Test periods for the other operating conditions, and nested networks of up to 160 sensors: python build_subsets.py"""

import json, pickle, numpy as np, pandas as pd
from networks import *

E = pickle.load(open(C + "/test.pkl", "rb"))
lim = {"PM2.5": 1, "Temperature": 1, "Traffic": 4, "Load": 4, "Hospital": 4}
sub = []
for i, e in enumerate(E):
    if sum(E[j]["net"] == e["net"] for j in sub) < lim[e["domain"]]:
        sub.append(i)
json.dump(sub, open(C + "/sub_index.json", "w"))
pickle.dump([E[i] for i in sub], open(C + "/test_sub.pkl", "wb"))
print(len(sub), "periods")
pm = pickle.load(open(C + "/pm_cities.pkl", "rb"))
P = lambda d: pd.DataFrame(d, index=["x", "y"]).T
S = []
for c, n, m in (
    ("Sofia", 4, 160),
    ("Warsaw", 1, 80),
    ("Eindhoven", 1, 80),
    ("Budapest", 1, 40),
    ("Vienna", 1, 40),
    ("Graz", 1, 40),
):
    _, V, pos = pm[c]
    S += make(
        "PM2.5", c, "test", V, P(pos).loc[V.columns], n, 4242, nmin=m, nmax=m, tf=np.log1p, sdmin=0.15, tries=1500
    )
pickle.dump(S, open(C + "/test_size.pkl", "wb"))
print([(e["net"], e["X"].shape) for e in S])
