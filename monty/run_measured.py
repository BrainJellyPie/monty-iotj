"""Test periods without interpolated values and without later information: python run_measured.py <worker> <workers>
A missing reading of the operating phase is never named and never evaluated; gaps of the commissioning phase are filled from this phase alone.
"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble
from run_conditions import base, rest_msg
from networks import measured_series

torch.set_num_threads(1)
w, W = int(sys.argv[1]), int(sys.argv[2])
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 999
CFG = {r: json.load(open(f"{Cc}/truncated_constants_{r}.json")) for r in ("max", "rest")}
full = nets_of("main")
out = Cc + "/measured"
os.makedirs(out, exist_ok=True)
fo = open(f"{Cc}/measured_{w}.jsonl", "w")


def named(X, H, h, D):
    """highest measured reading of the sensors that do not rest (h = 0: maximum rule); the receiver does not know which readings are missing"""
    T, N = X.shape
    R = np.zeros((T, 1), int)
    hi = np.full((T, N), np.inf)
    last = np.full(N, -(10**6))
    for t in range(T):
        if t >= D and not H[t].any():
            continue  # nothing was measured, and no message is sent
        g = H[t] if H[t].any() else np.ones(N, bool)
        r = t - last <= h if h else np.zeros(N, bool)
        c = ~r & g
        if not c.any():
            r = np.zeros(N, bool)
            c = g
        j = int(np.argmax(np.where(c, X[t], -np.inf)))
        R[t, 0] = j
        hi[t] = np.where(r, np.inf, X[t, j])
        last[j] = t
    return R, np.full((T, N), -np.inf), hi


def tk(X, D, dow, msg, rule, ok):
    q = CFG[rule]
    return monty(
        X,
        D,
        dow=dow,
        msg=msg,
        k=1,
        ok=ok,
        comm={**q["c"], **({"warps": WARPS} if q["warps"] else {})},
        switch=False,
        huber=0.0,
        tau=0.0,
        sweeps=1,
    ).mean()


SRC = measured_series()
for i, e in list(enumerate(pickle.load(open(Cc + "/test.pkl", "rb"))))[w::W][:lim]:
    t0 = time.time()
    X0, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    V = SRC[e["net"]].copy()
    V.columns = V.columns.astype(str)
    a = V.index.get_loc(pd.Timestamp(e["t0"]))
    B = V.iloc[a : a + len(X0)][e["names"]].values.astype(float)
    H = np.isfinite(B)
    B[:D] = pd.DataFrame(B[:D]).interpolate(limit_direction="both").values
    X = (
        np.log1p(B)
        if e["domain"] == "PM2.5"
        else B / np.maximum(np.quantile(B[:D], 0.995, axis=0), 1e-9) if e["domain"] == "Load" else B
    )
    dev = float(np.nanmax(np.abs((X - X0)[H])))
    m, mm = named(X, H, 2, D), named(X, H, 0, D)
    ok = np.r_[np.ones(D, bool), H[D:].any(1)]
    X[D:][~H[D:].any(1)] = 0.0
    import gating as rf

    F3(
        np.nan_to_num(X), D, dow
    )  # sets the evaluation of the six estimators in the commissioning phase to the resting rule; its estimates are not used
    f, M = rf.features(X, D, dow, "max", 1, ok=ok, msg=m)
    P = {
        "MONTY": ensemble(full, f, M)[0],
        "Single filter": M.mean(),
        "Truncated Kalman": tk(X, D, dow, m, "rest", ok),
        "Truncated Kalman, maximum": tk(X, D, dow, mm, "max", ok),
    }
    P.update({n: p for n, (p, _) in base(X, D, dow, m, ok).items() if n != "Truncated Kalman"})
    U = H[D:]
    T = np.where(U, X[D:], 0.0)
    r = lambda p: float(np.sqrt((((p - T) ** 2)[U]).mean()))
    ref = r(M.b)
    bad = {n: int((~np.isfinite(p)).sum()) for n, p in P.items() if not np.isfinite(p).all()}
    assert not bad, (e["net"], bad, int(H[np.arange(len(X)), m[0][:, 0]].sum()), len(X))
    ch = float((rest_msg(X0, D)[0][D:, 0] != m[0][D:, 0]).mean())
    fo.write(
        json.dumps(
            dict(
                i=i,
                domain=e["domain"],
                net=e["net"],
                dev=dev,
                missing=float(1 - U.mean()),
                changed=ch,
                empty=int((~ok).sum()),
                ref=ref,
                **{"e " + n: r(p) for n, p in P.items()},
            )
        )
        + "\n"
    )
    fo.flush()
    np.savez_compressed(f"{out}/{i:03d}.npz", P=P["MONTY"].astype("f4"), T=P["Truncated Kalman"].astype("f4"), H=U)
    print(
        i,
        e["net"],
        round(r(P["MONTY"]) / ref, 3),
        round(r(P["Truncated Kalman"]) / ref, 3),
        "missing",
        round(1 - U.mean(), 4),
        "changed",
        round(ch, 3),
        "dev",
        dev,
        round(time.time() - t0, 1),
        flush=True,
    )
fo.close()
print("done")
