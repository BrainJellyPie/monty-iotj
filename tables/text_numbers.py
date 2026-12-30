"""Numbers in the text of the supplementary material that the tables do not contain: python text_numbers.py
Writes text_numbers.json into work/results/tables."""

import glob, json, os, sys, numpy as np, pandas as pd
from scipy.integrate import quad
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT + "/figures", ROOT + "/monty"]
from data import *
from core import commission, FLAT, WARPS
from gating import BANK, MAIN
from networks import measured_series

O = {}
os.makedirs(RES + "/tables", exist_ok=True)
domains = [e["domain"] for e in TS]
unpack = lambda e: (np.asarray(e["X"], float), e["D"], pd.Timestamp(e["t0"]).dayofweek)

# standardized residuals of the commissioning phases without and with the transform
for n, w in (("without transform", FLAT), ("with transform", WARPS)):
    q, k = [], []
    for e in TS:
        X, D, dow = unpack(e)
        Z = commission(X[:D], dow, **{**BANK[MAIN]["c"], "warps": w})["Z"]
        Z = (Z - Z.mean(0)) / Z.std(0)
        q.append(np.quantile(Z, 0.999))
        k.append((Z**4).mean() - 3)
    O[f"residuals, {n}"] = dict(quantile999=np.mean(q), excess_kurtosis=np.mean(k))
O["quantile999 of the normal distribution"] = norm.ppf(0.999)

# expected difference between one maximum of 30 sensors and the best estimate, and its error if the scale is wrong by 10 %
N = 30
w = lambda u: u + np.exp(norm.logpdf(u) - norm.logcdf(u))
m = quad(lambda u: w(u) * N * np.exp(norm.logpdf(u) + (N - 1) * norm.logcdf(u)), -12, 14, limit=400, points=[0, 2, 4])[
    0
]
O["scale wrong by 10 percent"] = dict(expected_difference=m, increase_of_the_error=(1 - 1 / N) * 0.1**2 * m**2)

# hours that are interpolated, and gaps that extend across the end of the commissioning phase
S = {n: V.rename(columns=str) for n, V in measured_series().items()}
miss, cross, pairs = [], 0, 0
for e in TS:
    V = S[e["net"]]
    a = V.index.get_loc(pd.Timestamp(e["t0"]))
    B = V.iloc[a : a + len(e["X"])][e["names"]].isna().values
    miss.append((B.sum(), B.size))
    cross += int((B[e["D"] - 1] & B[e["D"]]).sum())
    pairs += B.shape[1]
miss = np.array(miss)
O["interpolated"] = dict(share=miss[:, 0].sum() / miss[:, 1].sum(), gaps_across_the_end=cross, pairs=pairs)

# maximum rule: share of the messages of the two most frequent sensors, and maxima beyond the range of the quantizer
top, beyond, hours = [], 0, 0
for i, e in enumerate(TS):
    X, D, _ = unpack(e)
    top.append(np.sort(ep(i)[1]["rep"].mean(0))[-2:].sum())
    a, c = X[:D].min(), X[:D].max()
    beyond += int((X[D:].max(1) > a + 2 * (c - a)).sum())
    hours += len(X) - D
O["share of the two most frequent sensors, maximum rule"] = pd.Series(top).groupby(domains).mean().to_dict()
O["highest readings beyond the range of the quantizer"] = dict(hours=beyond, of=hours)

# selection of the constants of the truncated Kalman filter, and messages that change without interpolated values
for r in ("max", "rest"):
    q = pd.DataFrame(json.load(open(f"{C}/truncated_constants_{r}.json"))["rows"])
    O[f"change of the error by the selected constants of the truncated Kalman filter, {r}"] = (
        np.exp(np.log(q.rel / q.base).groupby(q.domain).mean().mean()) - 1
    )
q = pd.concat([jl(f) for f in sorted(glob.glob(f"{C}/measured_[0-9].jsonl"))])
O["share of messages that name another sensor without interpolated values"] = q.changed.mean()

# networks in which the distance after three passes is smaller than the Monte Carlo error
q = pd.DataFrame(json.load(open(C + "/truncation.json")))
O["share of random networks with a distance below the Monte Carlo error"] = (q.ep < q.mce).mean()


def airtime(n, sf):
    """seconds for a payload of n bytes with 125 kHz, coding rate 4/5, and the optimization for low data rates"""
    k = 8 + max(int(np.ceil((8 * (n + 13) - 4 * sf + 44) / (4 * (sf - 2)))) * 5, 0)
    return (k + 12.25) * 2**sf / 125e3


O["airtime per day, spreading factor 11"] = {n: 24 * airtime(n, 11) for n in (2, 4)}
json.dump(O, open(RES + "/tables/text_numbers.json", "w"), default=float, indent=1)
print(json.dumps(O, default=float, indent=1))
