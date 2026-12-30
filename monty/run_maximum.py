"""MONTY with maximum: the maximum of the network and two readings of the sensors in turn: python run_maximum.py <inputs|eval>"""

import sys, os, json, pickle, time, numpy as np, pandas as pd, torch
from gating_inputs import *
from receiver import nets_of, ensemble

torch.set_num_threads(1)


def mix_msg(X, D, k=2, ok=None):
    """reading 1 is the maximum and bounds all other sensors, readings 2 and 3 are those of the next sensors in turn; a sensor that is already named is omitted"""
    T, N = X.shape
    R = np.zeros((T, k + 1), int)
    R[:, 0] = X.argmax(1)
    for t in range(T):
        for q in range(1, k + 1):
            j = (t * k + q - 1) % N
            while j in R[t, :q]:
                j = (j + k) % N if N % k or q > N // k else (j + 1) % N
            R[t, q] = j
    hi = np.repeat(X.max(1)[:, None], N, 1)
    if ok is not None:
        hi[~ok] = np.inf
    return R, np.full((T, N), -np.inf), hi


def F_mix(X, D, dow, ok=None):
    def replay(X_, D_, dow_, rule_, k_):
        D1 = int(round(D * 0.7 / 24)) * 24
        e = X[:D]
        m = mix_msg(e, D1)
        r = []
        for q in BANK.values():
            B = monty(e, D1, dow=dow, msg=m, k=3, comm=q["c"], **q["o"])
            r.append(np.sqrt(((B.mean() - X[D1:D])[~B.M] ** 2).mean()))
        b, s = frame(e, D1, dow, BANK[MAIN]["c"])
        y = recall(e, D1, D1, m[0], np.ones(D, bool), dow, b, s, 60)
        r.append(np.sqrt(((B.fix(b[D1:] + s[D1:] * y) - X[D1:D])[~B.M] ** 2).mean()))
        B0 = np.sqrt(((B.fix(B.b) - X[D1:D])[~B.M] ** 2).mean())
        return np.log((np.array(r + [B0]) + 1e-9) / (B0 + 1e-9))

    gating.replay = replay
    return gating.features(X, D, dow, "max", 3, ok=ok, msg=mix_msg(X, D, 2, ok))


if __name__ == "__main__" and sys.argv[1] == "inputs":
    E = pickle.load(open(Cc + "/pretrain.pkl", "rb"))
    rng = np.random.default_rng(7)
    F = []
    t = time.time()
    for i, e in enumerate(E):
        X, D, ok = np.asarray(e["X"], float), e["D"], None
        dow = pd.Timestamp(e["t0"]).dayofweek
        u = rng.random(2)
        if u[0] > 0.85:
            ok = np.ones(len(X), bool)
            ok[D:] = rng.random(len(X) - D) > rng.uniform(0.05, 0.4)
        if u[1] > 0.85:
            c = int(rng.choice([4, 7, 10])) * 24
            X = X[D - c :]
            dow = (dow + (D - c) // 24) % 7
            D = c
            ok = None if ok is None else ok[-len(X) :]
        f, _ = F_mix(X, D, dow, ok)
        f = {q: (v.astype("f2") if v.dtype == np.float32 else v) for q, v in f.items()}
        f["domain"], f["net"] = e["domain"], e["net"]
        F.append(f)
        if i % 100 == 0:
            print(i, round(time.time() - t), flush=True)
    pickle.dump(F, open(Cc + "/inputs_mix.pkl", "wb"), protocol=4)
    print("done", len(F), round(time.time() - t))
if __name__ == "__main__" and sys.argv[1] == "eval":
    ns = nets_of("mix", (0,))
    fl = nets_of("main")
    fo = open(Cc + "/maximum_0.jsonl", "w")
    for part in ("test", "test_sub"):
        for i, e in enumerate(pickle.load(open(f"{Cc}/{part}.pkl", "rb"))):
            X, D = np.asarray(e["X"], float), e["D"]
            dow = pd.Timestamp(e["t0"]).dayofweek
            T = X[D:]
            N = X.shape[1]
            f, M = F_mix(X, D, dow)
            m = mix_msg(X, D)
            B = monty(
                X,
                D,
                dow=dow,
                msg=(m[0], m[1], np.full(X.shape, np.inf)),
                k=3,
                comm=BANK[MAIN]["c"],
                trunc=False,
                **BANK[MAIN]["o"],
            )
            R = {
                "both | single": M.mean(),
                "both | complete0": ensemble(fl, f, M)[0],
                "both, ignored | single": B.mean(),
            }
            if ns:
                R["both | complete"] = ensemble(ns, f, M)[0]
            for n, P in R.items():
                er = P.max(1) - T.max(1)
                fo.write(
                    json.dumps(
                        dict(
                            part=part,
                            i=i,
                            domain=e["domain"],
                            net=e["net"],
                            N=N,
                            m=n,
                            k=2,
                            every=1,
                            bits=8 + int(np.ceil(np.log2(N))) + 16,
                            all=float(np.sqrt(((P - T) ** 2).mean())),
                            ref=float(np.sqrt(((M.b - T) ** 2).mean())),
                            mx=float(np.sqrt((er**2).mean())),
                            mxc=float(np.sqrt((er**2).mean())),
                            hit=float((P.argmax(1) == T.argmax(1)).mean()),
                            three=0.0,
                        )
                    )
                    + "\n"
                )
    fo.close()
    print("done")
