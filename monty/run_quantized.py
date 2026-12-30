"""Messages whose values are sent with 8 bits: python run_quantized.py <worker> <workers>"""

import sys, json, pickle, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble
from run_maximum import mix_msg, F_mix

torch.set_num_threads(1)
full, mix, turn = nets_of("main"), nets_of("mix", (0,)), nets_of("turn", (0,))
w_, W_ = int(sys.argv[1]), int(sys.argv[2])
fo = open(f"{Cc}/quantized_{w_}.jsonl", "w")


def levels(A, up=False):
    """uniform levels over the range of the commissioning phase, extended by one half of its width downward and by its full width upward"""
    a, c = A.min(0), A.max(0)
    lo, g = a - 0.5 * (c - a), 2.5 * (c - a) / 256
    return lo, g


def send(X, D, up):
    """readings as the receiver gets them; rounded upward if the value also serves as an upper bound"""
    lo, g = levels(X[:D].ravel())
    f = np.ceil if up else lambda v: np.floor(v) + 0.5
    Y = X.copy()
    Y[D:] = lo + g * np.clip(f((X[D:] - lo) / g), 1 if up else 0.5, 256 if up else 255.5)
    return Y, g


def parts8(X, D, dow, k, q8):
    p = commission(X[:D], dow, ridge=0.1, shrink=0.1, hetero=0.5)
    T, N = X.shape
    h, we = calendar(T, dow)
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    V = np.linalg.eigh(np.cov((X[:D] - b[:D]).T))[1][:, -k:]
    Y = ((X - b) - s * p["mz"]) @ V
    lo, g = levels(Y[:D])
    m, P = p["z0"].copy(), p["Q"] * 0.5
    F, Q = p["Phi"], p["Q"]
    out = np.zeros((T - D, N))
    if q8:
        Y = lo + g * np.clip(np.floor((Y - lo) / g) + 0.5, 0.5, 255.5)
    for t in range(D, T):
        m = F @ m
        P = F @ P @ F.T + Q
        A = (V * s[t][:, None]).T
        S = A @ P @ A.T + np.diag((g**2 / 12 if q8 else 0 * g) + 1e-6)
        K = np.linalg.solve(S, A @ P).T
        m = m + K @ (Y[t] - A @ m)
        P = P - K @ A @ P
        P = (P + P.T) / 2
        out[t - D] = b[t] + s[t] * (m + p["mz"])
    return out, b[D:]


def est(kind, X, D, dow, q8):
    """estimates of all sensors and of the network maximum before its correction"""
    X = np.asarray(X, float)
    T, N = X.shape
    if kind == "components":
        P, b = parts8(X, D, dow, 2, q8)
        return P, b, P.max(1)
    if kind == "robin":
        Y, g = send(X, D, False) if q8 else (X, 0.0)
        f, M = F3(Y, D, dow, "robin", 2, 2)
        P = ensemble(turn, f, M)[0]
        return P, M.b, P.max(1)
    Y, g = send(X, D, True) if q8 else (X, 0.0)
    eps = 1e-9 * (X - X[:D].min())
    Y = Y.copy()
    Y[D:] = Y[D:] + (eps[D:] if q8 else 0.0)
    if kind == "resting":
        f, M = F3(Y, D, dow)
        P = np.where(M.M, Y[D:] - g / 2, ensemble(full, f, M)[0])
        return P, M.b, P.max(1)
    f, M = F_mix(Y, D, dow)
    P = np.where(M.M, Y[D:] - g / 2, ensemble(mix, f, M)[0])
    return P, M.b, Y[D:].max(1) - g / 2


for i, e in list(enumerate(pickle.load(open(Cc + "/test.pkl", "rb"))))[w_::W_]:
    X, D = np.asarray(e["X"], float), e["D"]
    dow = pd.Timestamp(e["t0"]).dayofweek
    T = X[D:]
    D1 = int(round(D * 0.7 / 24)) * 24
    for kind in ("resting", "maximum and two", "robin", "components"):
        for q8 in (False, True):
            P, b, mx = est(kind, X, D, dow, q8)
            off = 0.0
            if kind != "maximum and two":
                _, _, m1 = est(kind, X[:D], D1, dow, q8)
                off = float((X[D1:D].max(1) - m1).mean())
            er = mx - T.max(1)
            er = er + off * (np.abs(er) > (0 if q8 else 1e-9))
            fo.write(
                json.dumps(
                    dict(
                        i=i,
                        domain=e["domain"],
                        net=e["net"],
                        N=X.shape[1],
                        m=kind,
                        q8=q8,
                        all=float(np.sqrt(((P - T) ** 2).mean())),
                        ref=float(np.sqrt(((b - T) ** 2).mean())),
                        mx=float(np.sqrt((er**2).mean())),
                    )
                )
                + "\n"
            )
    fo.flush()
    print(i, flush=True)
fo.close()
print("done")
