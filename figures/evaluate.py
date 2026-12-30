"""One row per method, message and period: errors of all sensors, intervals and uses. Writes metrics.csv: python evaluate.py"""

import os, numpy as np, pandas as pd
from scipy.stats import norm
from data import RES, TS
import data

C = data.C + "/"
E = TS
CL = [
    "Profile",
    "Kriging",
    "Kalman filter",
    "Robust Kalman",
    "Truncated Kalman",
    "Projected Kalman",
    "Temporal MF",
    "Analog hours",
    "Extra Trees",
]
NN = [
    "MLP",
    "BRITS",
    "SAITS",
    "ModernTCN",
    "TSMixer",
    "iTransformer",
    "GRIN",
    "ImputeFormer",
    "KITS",
    "CSDI",
    "not-MIWAE",
]
TAU = (np.arange(40) + 0.5) / 40
ZT = norm.ppf(TAU)


def crps(m, s, t, hi):
    r = np.zeros_like(t)
    for a, z in zip(TAU, ZT):
        q = np.minimum(m + z * s, hi)
        d = t - q
        r += np.maximum(a * d, (a - 1) * d)
    return 2 * r / len(TAU)


def row(P, T, M, hi, b, dom, s=None):
    P = np.where(M, T, np.minimum(P, hi))
    e = P - T
    u = ~M
    ref = np.sqrt(((b - T) ** 2).mean())
    k = 5
    A = np.argsort(-T, 1)[:, :k]
    B = np.argsort(-P, 1)[:, :k]
    o = dict(
        rel=np.sqrt((e**2).mean()) / ref,
        rmse=np.sqrt((e**2).mean()),
        bias=e[u].mean(),
        mx=np.sqrt(((P.max(1) - T.max(1)) ** 2).mean()) / ref,
        top5=np.mean([len(set(x) & set(y)) / k for x, y in zip(A, B)]) * 100,
    )
    if dom == "PM2.5":
        c, d = np.expm1(P), np.expm1(T)
        o["mae"] = np.abs(c - d).mean()
        L = len(c) // 24 * 24
        dd = lambda a: a[:L].reshape(-1, 24, a.shape[1]).mean(1)
        o["over"] = np.abs((dd(c) > 15).mean(1) - (dd(d) > 15).mean(1)).mean() * 100
    o["crps"] = (np.abs(e)[u].mean() if s is None else crps(P, s, T, hi)[u].mean()) / ref
    if s is not None:
        for q in (0.5, 0.8, 0.9):
            z = norm.ppf(0.5 + q / 2)
            o[f"cov{int(q * 100)}"] = ((T >= P - z * s) & (T <= np.minimum(P + z * s, hi) + 1e-9))[u].mean() * 100
    return o


if __name__ == "__main__":
    import json

    R = []
    KF = json.load(open(C + "interval_factors.json"))
    for i, e in enumerate(E):
        T = np.asarray(e["X"], float)[e["D"] :]
        z = np.load(f"{C}classical_maximum/{i:03d}.npz")
        q = np.load(f"{C}monty_test/{i:03d}.npz")
        c = np.load(f"{C}classical_resting/{i:03d}.npz")
        tk = np.load(f"{C}truncated/{i:03d}.npz")
        b = z["c_Profile"].astype(float)
        H1 = np.repeat(T.max(1)[:, None], T.shape[1], 1)
        M1, M2, H2 = z["rep"], q["rep"], q["hi"].astype(float)
        add = lambda m, rule, P, M, H, s=None: R.append(
            dict(
                i=i,
                domain=e["domain"],
                net=e["net"],
                N=T.shape[1],
                method=m,
                rule=rule,
                **row(P.astype(float), T, M, H, b, e["domain"], None if s is None else s.astype(float)),
            )
        )
        add("MONTY", "resting", q["P"], M2, H2, q["sd"] * float(q["cal"]))
        add("MONTY", "maximum", q["Pmax"], M1, H1)
        add("Balanced filter", "resting", q["steady"], M2, H2)
        add("Balanced filter", "maximum", z["steady"], M1, H1)
        for n in CL:
            if n == "Truncated Kalman":
                add(n, "maximum", tk["Pmax"], M1, H1, tk["sdmax"])
                add(n, "resting", tk["P"], M2, H2, tk["sd"] * float(tk["k"]))
                continue
            add(n, "maximum", z["c_" + n], M1, H1, z["c__v_" + n] if "c__v_" + n in z else None)
            add(n, "resting", c[n], M2, H2, c["sd_" + n] * KF[str(i)][n] if "sd_" + n in c.files else None)
        for n in NN:
            add(n, "maximum", np.load(f"{C}neural_maximum/{i:03d}_{n}_0.npz")["P"], M1, H1)
            f = f"{C}neural_resting/{i:03d}_{n}.npz"
            if os.path.exists(f):
                add(n, "resting", np.load(f)["P"], M2, H2)
            f = f"{C}neural_pretrained/{i:03d}_{n}.npz"
            if os.path.exists(f):
                add(n, "resting, more networks", np.load(f)["P"], M2, H2)
                add(n, "resting, other networks only", np.load(f)["P0"], M2, H2)
    R = pd.DataFrame(R)
    n = R.groupby(["method", "rule"]).i.transform("size")
    one = [i for i, e in enumerate(E) if e["net"] not in {q["net"] for q in E[:i]}]
    R = R[(n == 77) | R.i.isin(one)]
    R.to_csv(RES + "/metrics.csv", index=False)
    print(R.groupby("rule").method.nunique().to_dict())
