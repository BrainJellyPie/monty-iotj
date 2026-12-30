"""Errors without interpolated values with bootstrap intervals over networks and periods: python summarize_measured.py"""

from paths import CACHE
import glob, json, numpy as np, pandas as pd

Z = (
    pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{CACHE}/measured_[0-9].jsonl"))])
    .sort_values("i")
    .set_index("i")
)
dom = Z.domain
names = [c[2:] for c in Z.columns if c.startswith("e ")]
R = pd.DataFrame({n: Z["e " + n] / Z.ref for n in names})
gm = lambda v: np.exp(np.log(v).groupby(dom).mean())
total = lambda v: float(np.exp(np.log(gm(v)).mean()))


def change(a, b):
    l = np.log(a / b)
    g = {}
    for i in l.index:
        g.setdefault(dom[i], {}).setdefault(Z.net[i], []).append(l[i])
    r = np.random.default_rng(0)
    B = []
    m = np.mean([l[dom == k].mean() for k in g])
    for _ in range(2000):
        s = []
        for n in g.values():
            k = list(n)
            s.append(
                np.concatenate(
                    [
                        np.array(n[k[q]])[r.integers(0, len(n[k[q]]), len(n[k[q]]))]
                        for q in r.integers(0, len(k), len(k))
                    ]
                ).mean()
            )
        B.append(np.mean(s))
    n = l.groupby(Z.net).mean()
    return dict(
        ch=(np.exp(m) - 1) * 100,
        lo=(np.exp(np.quantile(B, 0.025)) - 1) * 100,
        hi=(np.exp(np.quantile(B, 0.975)) - 1) * 100,
        nets=int((n < 0).sum()),
        of=len(n),
        periods=int((l < 0).sum()),
    )


out = {
    k: change(R["MONTY"], R[n])
    for k, n in dict(
        rest="Truncated Kalman",
        mx="Truncated Kalman, maximum",
        single="Single filter",
        robust="Robust Kalman",
        trees="Extra Trees",
    ).items()
}
json.dump(
    dict(**out, err={n: total(R[n]) for n in names}, dom={n: gm(R[n]).to_dict() for n in names}),
    open(CACHE + "/measured_summary.json", "w"),
    default=float,
)
print({n: round(total(R[n]), 3) for n in names})
