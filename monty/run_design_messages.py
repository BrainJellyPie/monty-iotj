"""Messages with the maximum of all sensors in the design periods, read by the balanced filter: python run_design_messages.py
The rules with a rest alone are evaluated in the same periods by run_rules.py."""

from paths import CACHE
import pickle, numpy as np, pandas as pd
from gating import *
from run_messages import both_msg
from run_maximum import mix_msg

out = []
for i, e in enumerate(pickle.load(open(CACHE + "/design.pkl", "rb"))):
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    T = X[D:]
    for n, m in (("maximum and two in turn", mix_msg(X, D)), ("maximum and rest", both_msg(X, D))):
        B = monty(X, D, dow=dow, msg=m, k=m[0].shape[1], comm=BANK[MAIN]["c"], **BANK[MAIN]["o"])
        out.append(
            dict(
                i=i,
                domain=e["domain"],
                net=e["net"],
                m=n,
                rel=np.sqrt(((B.mean() - T) ** 2).mean()) / np.sqrt(((B.b - T) ** 2).mean()),
            )
        )
    print(i, e["net"], flush=True)
R = pd.DataFrame(out)
R.to_csv(CACHE + "/design_messages.csv", index=False)
print(np.exp(np.log(R.rel).groupby([R.m, R.domain]).mean().unstack().mean(axis=1)).round(3))
