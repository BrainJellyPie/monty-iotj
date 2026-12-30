"""Information in one message: numerical integration and Monte Carlo estimates"""

from paths import RESULTS
import json, os, numpy as np
from scipy.stats import norm
from scipy.integrate import quad

rng = np.random.default_rng(0)
out = {}


def info(N):
    """Fisher information (in units of one ordinary reading) and expected maximum of N standard normals"""
    f = lambda u: N * norm.pdf(u) * norm.cdf(u) ** (N - 1)
    s = lambda u: u - (N - 1) * np.exp(norm.logpdf(u) - norm.logcdf(u))
    return (
        quad(lambda u: s(u) ** 2 * f(u), -12, 12, limit=400, points=[0, 2, 4])[0],
        quad(lambda u: u * f(u), -12, 12, limit=400, points=[0, 2, 4])[0],
    )


G = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320]
out["N"] = G
out["I"], out["a"] = map(list, zip(*[info(n) for n in G]))


# Monte Carlo: maximum-likelihood level from K = 24 independent messages, silence read, ignored, and random sensor
def mc(N, K=24, reps=4000):
    X = rng.normal(size=(reps, K, N))
    m = X.max(2)
    c = np.zeros(reps)
    for _ in range(40):  # Newton steps on the exact likelihood
        u = m - c[:, None]
        h = np.exp(norm.logpdf(u) - norm.logcdf(u))
        g = (u - (N - 1) * h).sum(1)
        H = (1 - (N - 1) * (-u * h - h * h) * 1.0).sum(1)
        H = (1 + (N - 1) * (u * h + h * h)).sum(1)
        c = c + np.clip(g / H, -1, 1)
    return (
        float(1 / (K * c.var())),
        float(c.mean()),
        float(m.mean()),
        float((c**2).mean() ** 0.5),
        float((m.mean(1) ** 2).mean() ** 0.5),
        float((X[:, :, 0].mean(1) ** 2).mean() ** 0.5),
    )


out["mcN"] = [2, 5, 10, 20, 40, 80, 160]
out["mc"] = [mc(n) for n in out["mcN"]]


# one sensor lies d above the others: information of a message about the level of the others
def dominated(N, d, n=60000):
    e = rng.normal(size=(n, N))
    e[:, 0] += d
    j = e.argmax(1)
    m = e.max(1)
    u = m
    u0 = m - d
    h = np.exp(norm.logpdf(u) - norm.logcdf(u))
    h0 = np.exp(norm.logpdf(u0) - norm.logcdf(u0))
    # score with respect to the common level of sensors 1..N-1 only; sensor 0's own level is unknown, so its reading says nothing about it
    s = np.where(j == 0, -(N - 1) * h, u - (N - 2) * h)
    mean = s.mean()
    return float((s**2).mean() - mean**2)


out["cap_d"] = list(np.arange(0, 6.01, 0.5))
out["cap"] = {str(N): [dominated(N, d) for d in out["cap_d"]] for N in (10, 30, 100)}
out["cap_rest"] = {str(N): info(N - 1)[0] for N in (10, 30, 100)}
json.dump(out, open(RESULTS + "/theory.json", "w"))
print("information", np.round(out["I"], 2))
