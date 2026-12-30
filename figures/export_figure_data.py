"""Collect every plotted number once from the saved evaluation files into figure_data.npz, and the numbers of the tables into table_data.json: python export_figure_data.py"""

import os, json, glob, numpy as np, pandas as pd
from data import *
import evaluate as V
from scipy.stats import norm, wilcoxon
from scipy.integrate import quad

OUT = {}
J = {}
T3 = {}


def put(f, **k):
    for a, b in k.items():
        OUT[f"{f}/{a}"] = np.asarray(b)


def js(f, **k):
    J.setdefault(f, {}).update(k)


KFAC = json.load(open(C + "/interval_factors.json"))


def rest(i):
    c = dict(np.load(f"{C}/classical_resting/{i:03d}.npz"))
    t = np.load(f"{C}/truncated/{i:03d}.npz")
    c["Truncated Kalman"] = t["P"]
    c["sd_Truncated Kalman"] = t["sd"] * float(t["k"])
    c.update({"sd_" + k: c["sd_" + k] * v for k, v in KFAC[str(i)].items() if k != "Truncated Kalman"})
    return np.load(f"{C}/monty_test/{i:03d}.npz"), c


rd = lambda n: pd.concat([jl(f) for f in sorted(glob.glob(f"{C}/{n}_[0-9].jsonl"))])
mt = pd.read_csv(RES + "/metrics.csv")
info = mt.drop_duplicates("i").set_index("i")
netdom = info.drop_duplicates("net").set_index("net").domain
NB = 2000


def draws(ids, seed=0):
    """bootstrap samples of periods: the networks of a domain and the periods of a network are drawn with replacement"""
    r = np.random.default_rng(seed)
    g = {}
    for i in ids:
        g.setdefault(info.domain[i], {}).setdefault(info.net[i], []).append(i)
    out = []
    for _ in range(NB):
        s = {}
        for d, n in g.items():
            k = list(n)
            s[d] = np.concatenate(
                [np.array(n[k[a]])[r.integers(0, len(n[k[a]]), len(n[k[a]]))] for a in r.integers(0, len(k), len(k))]
            )
        out.append(s)
    return out


_D = {}


def mean_ci(l):
    """mean of a logarithm over the periods of a domain and then over the domains, with a bootstrap interval"""
    l = l.dropna()
    key = tuple(l.index)
    _D[key] = _D.get(key) or draws(key)
    f = lambda s: np.mean([l[a].mean() if hasattr(a, "__len__") else a for a in s.values()])
    m = l.groupby(info.domain[l.index]).mean().mean()
    v = l.to_dict()
    b = [np.mean([np.mean([v[i] for i in a]) for a in s.values()]) for s in _D[key]]
    return float(m), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def change(a, b):
    l = np.log(a / b).dropna()
    m = [(np.exp(v) - 1) * 100 for v in mean_ci(l)]
    n = l.groupby(info.net[l.index]).mean()
    return dict(
        ch=m[0],
        lo=m[1],
        hi=m[2],
        wins=int((n < 0).sum()),
        nets=len(n),
        pw=int((l < 0).sum()),
        periods=len(l),
        p=float(wilcoxon(n).pvalue),
    )


def err(v):
    return [float(np.exp(x)) for x in mean_ci(np.log(v))]


def geo(q, col="rel", key="method"):
    g = np.exp(q.assign(l=np.log(q[col])).groupby([key, "domain"]).l.mean().unstack()[ORDER])
    g["All"] = np.exp(np.log(g[ORDER]).mean(axis=1))
    return g


S = lambda m, r: mt[(mt.method == m) & (mt.rule == r)].set_index("i").rel
Y = rd("monty_main")
hit = Y[Y.v == "hit"].set_index("i")
Y = Y[Y.v != "hit"]
Y["rel"] = Y["all"] / Y.ref
Y["mrel"] = Y.mx / Y.ref
YP = Y.pivot_table(index="i", columns="v", values="rel")
YM = Y.pivot_table(index="i", columns="v", values="mrel")
assert len(YP) == 77 and YP.notna().all().all()
dmean = lambda v: float(v.groupby(info.domain[v.index]).mean().mean())

# 1 the problem ---------------------------------------------------------------------------------------------
I = 6
e, z, T = ep(I)
q, c_ = rest(I)
H0, H1 = 24 * 14, 24 * 42
M = z["rep"]
M2 = q["rep"]
TT = np.expm1(T)
o = np.argsort(TT[H0:H1].mean(0))
N = T.shape[1]
kf = np.where(M, T, z["c_Kalman filter"].astype(float))
KF = np.expm1(kf)
MO = np.expm1(q["P"].astype(float))
mE = lambda P, M: ((P - TT) * ~M).sum(0) / (~M).sum(0)
eK, eM = mE(KF, M), mE(MO, M2)
mean = TT.mean(0)
bins = np.linspace(-1.9, 1.9, 77)
d1 = (kf - T)[~M]
d2 = (q["P"].astype(float) - T)[~M2]
put(
    "f1",
    truth=TT[H0:H1][:, o],
    sent=M[H0:H1][:, o],
    kf=KF[H0:H1][:, o],
    monty=MO[H0:H1][:, o],
    pos=np.asarray(e["pos"], float),
    mean=mean,
    eK=eK,
    eM=eM,
    share=np.sort(M.mean(0))[::-1] * 100,
    share2=np.sort(M2.mean(0))[::-1] * 100,
    bins=bins,
    hK=np.histogram(d1, bins, density=True)[0],
    hM=np.histogram(d2, bins, density=True)[0],
)
js(
    "f1",
    vmax=float(np.quantile(TT[H0:H1], 0.985)),
    vb=float(np.ceil(max(np.abs(eK).max(), np.abs(eM).max()))),
    vm0=float(mean.min()),
    vm1=float(np.quantile(mean, 0.97)),
    dK=float(d1.mean()),
    dM=float(d2.mean()),
    N=N,
    T=len(T),
    net=e["net"],
    above=float((eK > 0).mean()),
    top3=float(np.sort(M.mean(0))[::-1][:3].sum()),
)

# 3 theory --------------------------------------------------------------------------------------------------
t = json.load(open(RES + "/theory.json"))
rr = lambda u: np.exp(norm.logpdf(u) - norm.logcdf(u))
W_ = dict(limit=400, points=[0, 2, 4])


def I_(N):
    return quad(lambda u: (u + rr(u)) ** 2 * N * norm.pdf(u) * norm.cdf(u) ** (N - 1), -12, 14, **W_)[0]


def one(N, d):  # maximum rule, one of N sensors has the offset d
    n = N - 1
    pt = dict(limit=400, points=sorted({0, 2, d}))
    a = quad(lambda m: norm.pdf(m - d) * norm.cdf(m) ** n * (n * rr(m)) ** 2, -10, d + 12, **pt)[0]
    b = quad(
        lambda m: n * norm.pdf(m) * norm.cdf(m) ** (n - 1) * norm.cdf(m - d) * (m - (n - 1) * rr(m)) ** 2,
        -10,
        d + 12,
        **pt,
    )[0]
    return a + b


def rested(N, d, h=2):
    n = N - h - 1
    p = quad(lambda m: norm.pdf(m - d) * norm.cdf(m) ** n, -10, d + 12, limit=400, points=sorted({0, 2, d}))[0]
    s = h / (h + 1 / p)
    return s * I_(N - h) + (1 - s) * one(N - h, d)


dg_ = np.arange(0, 6.01, 0.5)
hr = np.arange(1, 29)
js(
    "f3",
    N=t["N"],
    I=t["I"],
    a30=t["a"][t["N"].index(30)],
    mcN=t["mcN"],
    mc=[x[0] for x in t["mc"]],
    d=dg_.tolist(),
    cap={str(n): [one(n, x) for x in dg_] for n in (10, 30, 100)},
    rest={str(n): [rested(n, x) for x in dg_] for n in (10, 30, 100)},
    h=hr.tolist(),
    guar={str(k): [(1 - k / (h + 1)) * I_(30 - int(h)) if h >= k else None for h in hr] for k in (1, 2, 4)},
)
ww = lambda u: u + rr(u)
dw = lambda u: 1 - u * rr(u) - rr(u) ** 2
ex = lambda f, N: quad(lambda u: f(u) * N * np.exp(norm.logpdf(u) + (N - 1) * norm.logcdf(u)), -12, 14, **W_)[0]


def er_(N):
    a = ex(ww, N)
    v = ex(dw, N) + ex(lambda u: ww(u) ** 2, N) - a * a
    return v**0.5, (v + a * a) ** 0.5


ng = np.unique(np.round(np.geomspace(2, 1000, 40)).astype(int))
ee = [er_(int(n)) for n in ng]
J["f3"].update(en=ng.tolist(), eu=[a[0] for a in ee], ei=[a[1] for a in ee])
T3["nsmall"] = max(n for n in range(2, 40) if er_(n)[0] < 1)
T3["errmax"] = max(a[0] for a in ee)
T3["err30"] = er_(30)
T3["I30"] = I_(30)

# 4 messages ------------------------------------------------------------------------------------------------
r = pd.read_csv(C + "/rules_test.csv")
r["rule"] = r.cfg.str.split(" # ").str[0]
x_ = pd.read_csv(C + "/summaries.csv")
x_ = x_[(x_.part == "test") & (x_.huber == 0)]
xc = pd.read_csv(C + "/choice_test.csv")
ig = pd.read_csv(C + "/silence_ignored.csv")
ig["rule"] = ig.cfg.str.split(" # ").str[0]
lt_ = ig[ig.rule == "max | ignored"].assign(rule="max | ignored, low trust", cfg="max | ignored, low trust # wary")
zi = rd("messages")
zi = zi[zi.m == "maximum, ignored | single"]
zi = pd.DataFrame(
    dict(
        i=zi.i,
        domain=zi.domain,
        net=zi.net,
        cfg="max | ignored # steady",
        rel=zi["all"] / zi.ref,
        maxerr=zi.mxc / zi.ref,
        rule="max | ignored",
    )
)
assert len(zi) == 77
ig = pd.concat([ig[ig.rule != "max | ignored"], zi, lt_])
r = pd.concat([r[~r.rule.isin(ig.rule.unique())], ig])
net = pd.concat(
    [
        r,
        x_.assign(rule=x_.kind, maxerr=x_.mx)[["i", "domain", "net", "rule", "rel", "maxerr"]],
        xc.assign(rule="c " + xc.m, maxerr=xc.mx)[["i", "domain", "net", "rule", "rel", "maxerr"]],
    ]
)
RP = net.pivot_table(index="i", columns="rule", values="rel")
RM = net.pivot_table(index="i", columns="rule", values="maxerr")
assert RP.notna().all().all()
RU = ["rest2 | ignored", "rest2 | read", "max | ignored", "max | read", "robin", "mean", "pc"]
hs = [0, 1, 2, 3, 6, 12, 24]
key = lambda h: "max | read" if h == 0 else f"rest{h} | read"
rest_ = {d: [gm(RP[key(h)][info.domain == d]) for h in hs] for d in ORDER}
top2 = pd.Series({i: float(np.sort(ep(i)[1]["rep"].mean(0))[-2:].sum()) for i in range(len(TS))})
qt = pd.qcut(top2, 4, labels=False)
DO = {"max | read": RP["max | read"], "rest2 | read": RP["rest2 | read"], "max | ignored": RP["max | ignored"]}
dq = {}
for n, v in DO.items():
    l = np.log(v / RP.robin)
    dq[n] = []
    for a in range(4):
        x = l[qt == a]
        rg = np.random.default_rng(a)
        b = [x.values[rg.integers(0, len(x), len(x))].mean() for _ in range(NB)]
        dq[n].append([float((np.exp(k) - 1) * 100) for k in (x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975))])
sil = {
    k: [float((np.exp(np.log(RP[f"{k} | read"] / RP[f"{k} | ignored"])[qt == a].mean()) - 1) * 100) for a in range(4)]
    for k in ("max", "rest2")
}
T3["dommean"] = [float((np.exp(np.log(RP["max | read"] / RP["mean"])[qt == a].mean()) - 1) * 100) for a in range(4)]
FR = {
    k: [err(RP[k])[0], dmean(RM[k])]
    for k in ["max | ignored", "max | read", "robin", "mean", "pc"]
    + [f"rest{h} | read" for h in hs[1:]]
    + ["c rest2 exc 0.5"]
}
FR.update(
    {
        "MONTY": [err(YP["MONTY"])[0], dmean(YM["MONTY"])],
        "MONTY, exception": [err(YP["MONTY, exception"])[0], dmean(YM["MONTY, exception"])],
        "MONTY, maximum rule": [err(YP["MONTY, maximum rule"])[0], dmean(YM["MONTY, maximum rule"])],
    }
)
FULL = {
    "rest2": err(YP["MONTY"]),
    "max": err(YP["MONTY, maximum rule"]),
    "robin": err(YP["in turn"]),
    "pc": err(YP["score"]),
}
MO = rd("monty_more")
MO["rel"] = MO["all"] / MO.ref
MO["mrel"] = MO.mx / MO.ref
MP = MO[MO.rel.notna()].pivot_table(index="i", columns="v", values="rel")
MM = MO[MO.mrel.notna()].pivot_table(index="i", columns="v", values="mrel")
FULL["mean"] = err(MP["mean"])
dd = lambda q, c: float(q.groupby("domain")[c].mean().mean())
LN = pd.concat([rd("lengths"), rd("lengths_four")])
MIX = jl(C + "/maximum_0.jsonl")
LN = pd.concat(
    [
        LN[~LN.m.isin(["components", "both | complete", "both | single"])],
        pd.read_csv(C + "/components_sub.csv"),
        MIX[MIX.part == "test_sub"],
    ]
)
LN["r"] = np.log(LN["all"] / LN.ref)
LN["mr"] = LN.mxc / LN.ref
LN["bits"] = LN.bits / LN.every
tri = lambda q: [dd(q, "bits"), float(np.exp(dd(q, "r"))), dd(q, "mr")]
BT = {
    n: [tri(q) for _, q in LN[LN.m == m].groupby("k")]
    for n, m in (
        ("MONTY", "resting | complete"),
        ("robin", "robin | complete"),
        ("components", "components"),
        ("both", "both | complete"),
        ("MONTY single", "resting | single"),
        ("robin single", "robin | single"),
        ("both single", "both | single"),
    )
}
sn = pd.read_csv(C + "/all_readings_sub.csv")
sn["r"] = np.log(sn.rel)
sn["bits"] = sn.b * sn.N / sn.ev
va = {f"{int(k)}/{int(e)}": tri(q) for (k, e), q in sn.groupby(["b", "ev"])}
s77 = pd.read_csv(C + "/all_readings_test.csv")
o = sorted(va, key=lambda x: (round(va[x][0], 2), va[x][1]))
fr = []
for x in o:
    if va[x][0] <= 110 and (not fr or va[x][1] < va[fr[-1]][1]):
        fr.append(x)
BT["vector"] = [va[x] for x in fr]
T3["front_all"] = fr
vv = np.array(BT["vector"])
T3["bits"] = BT
T3["bitsall"] = va
T3["bitsneed"] = float(np.exp(np.interp(-BT["MONTY"][0][1], -vv[:, 1], np.log(vv[:, 0]))))
js("f4", bits=BT)
PT2 = jl(C + "/component_receivers_0.jsonl")
T3["parts4"] = {
    f"{p_}|{k}|{m}": gmd
    for (p_, k, m), gmd in (
        (g_, float(np.exp(np.log(q["all"] / q.ref).groupby(q.domain).mean().mean())))
        for g_, q in PT2.groupby(["part", "k", "m"])
    )
}
PT2 = PT2[(PT2.part == "test") & (PT2.k == 2) & (PT2.m == "components | complete")].assign(m="components 2 | complete")
MG = pd.concat([rd("messages"), rd("messages_two")])
sm_ = pd.concat([pd.read_csv(C + "/summary_values.csv"), pd.read_csv(C + "/components_test.csv")])
MG = pd.concat(
    [
        MG[~MG.m.isin(sm_.m.unique())].replace(
            {"m": {"both | single": "max rest | single", "both | complete": "max rest | complete"}}
        ),
        sm_,
        MIX[MIX.part == "test"],
        PT2,
    ]
)
MG["rel"] = MG["all"] / MG.ref
MG["mr"] = MG.mxc / MG.ref
mp_ = MG.pivot_table(index="i", columns="m", values="rel")
T3["msgs"] = {
    m: dict(
        err=err(mp_[m]),
        dom={d: gm(mp_[m][info.domain == d]) for d in ORDER},
        mx=dd(q, "mr"),
        mx0=float((q.mx / q.ref).groupby(q.domain).mean().mean()),
        hit=dd(q, "hit"),
        three=dd(q, "three"),
    )
    for m, q in MG.groupby("m")
}
T3["snap"] = {int(v): [err(q.set_index("i").rel), dd(q, "mr")] for v, q in s77.groupby("ev")}
T3["msgch"] = {
    **{
        f"both | complete / all {v} h": change(mp_["both | complete"], s77[s77.ev == v].set_index("i").rel)
        for v in (2, 3)
    },
    **{
        f"resting | complete / all {v} h": change(mp_["resting | complete"], s77[s77.ev == v].set_index("i").rel)
        for v in (2, 3)
    },
    **{f"both | single / all {v} h": change(mp_["both | single"], s77[s77.ev == v].set_index("i").rel) for v in (2, 3)},
    **{
        f"{a} / {b}": change(mp_[a], mp_[b])
        for a, b in (
            ("resting | complete", "robin | complete"),
            ("resting | complete", "component | complete"),
            ("resting | complete", "mean | complete"),
            ("resting | single", "robin | single"),
            ("resting | single", "component | single"),
            ("resting | single", "mean | single"),
            ("both | complete", "resting | complete"),
            ("both | single", "resting | single"),
            ("error | single", "resting | single"),
            ("both | complete", "robin 2 | complete"),
            ("both | single", "both, ignored | single"),
            ("resting | complete", "robin 2 | complete"),
            ("both | single", "components 2 | single"),
        )
    },
}
BI = rd("bias")
BI["rel"] = BI["all"] / BI.ref
T3["bias"] = {
    f"{r_} {v}": {
        **{d: gm(q.rel[q.domain == d]) for d in ORDER},
        "All": float(np.exp(q.assign(l=np.log(q.rel)).groupby("domain").l.mean().mean())),
    }
    for (r_, v), q in BI.groupby(["rule", "v"])
}
SP = pd.concat([rd(n).assign(rule=n) for n in ("spikes", "spikes_check")])
SP["rel"] = SP["all"] / SP.ref
T3["spike"] = {
    f"{r_}|{m}|{x_}": [
        float(np.exp(q.assign(l=np.log(q.rel)).groupby("domain").l.mean().mean())),
        float(q.groupby("domain").named.mean().mean()),
    ]
    for (r_, m, x_), q in SP.groupby(["rule", "m", "x"])
}
SR = rd("joint")
SR["rel"] = SR["all"] / SR.ref
T3["stress"] = {
    m: {
        **{d: gm(q.rel[q.domain == d]) for d in ORDER},
        "All": float(np.exp(q.assign(l=np.log(q.rel)).groupby("domain").l.mean().mean())),
    }
    for m, q in SR.groupby("m")
}
pk = pd.read_csv(C + "/peaks.csv")
T3["peaks"] = (
    pk.groupby(["m", "domain"])[["first", "three", "five", "wait", "named"]].mean().groupby("m").mean().to_dict("index")
)
T3["filterci"] = {k: err(RP[k]) for k in RP}
FULL["exc"] = err(YP["MONTY, exception"])
T3["partsmax"] = {k: dmean(YM[k]) for k in YM}
T3["fullmsg"] = FULL
T3["more"] = {
    k: {**{d: gm(MP[k][info.domain == d]) for d in ORDER}, "All": err(MP[k])[0], "max": dmean(MM[k])} for k in MP
}
T3["lodo"] = change(MP["other domains"], MP["seed 0"])
T3["msgmean"] = change(YP["MONTY"], MP["mean"])
FULL["mean"] = T3["msgs"]["mean | complete"]["err"]
js(
    "f4",
    rules={k: err(RP[k]) for k in RU},
    full=FULL,
    hs=hs,
    rest={d: (np.array(v) / v[0]).tolist() for d, v in rest_.items()},
    front=FR,
    dq=dq,
    top2=[float(top2[qt == a].mean() * 100) for a in range(4)],
    sil=sil,
)
T3.update(
    rules={
        k: {**{d: gm(RP[k][info.domain == d]) for d in ORDER}, "All": err(RP[k])[0], "max": dmean(RM[k])} for k in RP
    },
    cfg={k.split(" # ")[0]: k.split(" # ")[1] for k in r.cfg.unique()},
    hit={k: dmean(hit[k]) for k in ("rest", "exc")},
    hitdom={k: hit[k].groupby(info.domain).mean().to_dict() for k in ("rest", "exc")},
    sil=sil,
    dq=dq,
    front=FR,
    full=FULL,
    msg={
        f"{a} / {b}": change(RP[a], RP[b])
        for a, b in (
            ("rest2 | read", "mean"),
            ("rest2 | read", "pc"),
            ("rest2 | read", "robin"),
            ("max | read", "robin"),
            ("max | read", "max | ignored"),
            ("rest2 | read", "rest2 | ignored"),
            ("rest2 | read", "max | read"),
            ("max | ignored", "robin"),
        )
    },
    msgfull={
        f"MONTY / {b}": change(YP["MONTY"], YP[b])
        for b in ("in turn", "score", "MONTY, maximum rule", "MONTY, exception", "MONTY, rest 6")
    },
    top2=top2.describe().to_dict(),
)

# 5 comparison --------------------------------------------------------------------------------------------------
base_ = mt[(mt.rule == "maximum") & mt.method.isin(V.CL + V.NN)]
mo = mt[(mt.rule == "resting") & mt.method.isin(["MONTY", "Balanced filter"])]
g = geo(base_).sort_values("All")
g = pd.concat([geo(mo).loc[["MONTY", "Balanced filter"]], g])
K = len(g)
P = base_.pivot_table(index="i", columns="method", values="rel")
same = mt[(mt.rule == "resting") & mt.method.isin(V.CL + V.NN)].pivot_table(index="i", columns="method", values="rel")
more = mt[mt.rule == "resting, more networks"].pivot_table(index="i", columns="method", values="rel")
a = S("MONTY", "resting")
assert P.notna().all().all()
ch = {m: change(a, P[m]) for m in P}
ch2 = {m: change(a[same[m].dropna().index], same[m]) for m in same}
ch3 = {m: change(a, more[m]) for m in more}
ch3["Recurrent network"] = change(a, YP["message only"])
ch["Balanced filter"] = change(a, S("Balanced filter", "maximum"))
ch2["Balanced filter"] = change(a, S("Balanced filter", "resting"))
full = [m for m in same if same[m].notna().all()]
one_ = geo(mt[(mt.rule == "resting") & mt.method.isin([m for m in full if m in V.CL])]).All.idxmin()
Ln = np.log(P).groupby(info.net).mean()
La = np.log(a).groupby(info.net).mean()
red = ((np.exp(La - Ln.min(axis=1)) - 1) * 100).sort_values()
cand = [np.log(a[same[m].dropna().index] / same[m].dropna()).groupby(info.net).mean() for m in same]
red1 = (np.exp(pd.concat(cand, axis=1).max(axis=1)) - 1) * 100
tb = {r_: {m: err(S(m, r_)) for m in ("Truncated Kalman", "Balanced filter", "MONTY")} for r_ in ("maximum", "resting")}
put("f5", Z=g[ORDER + ["All"]].values, pm=a.values, p1=same[one_].values, red=red.values, red1=red1[red.index].values)
js(
    "f5",
    fact={
        "maximum, filter, ignored": err(RP["max | ignored"]),
        "maximum, filter, used": err(RP["max | read"]),
        "maximum, complete, ignored": err(MP["maximum rule, silence ignored"]),
        "maximum, complete, used": err(YP["MONTY, maximum rule"]),
        "resting, filter, ignored": err(RP["rest2 | ignored"]),
        "resting, filter, used": err(RP["rest2 | read"]),
        "resting, complete, ignored": err(YP["silence ignored"]),
        "resting, complete, used": err(YP["MONTY"]),
    },
)
T3["fact"] = J["f5"]["fact"]
T3["steps"] = {
    "both": change(RP["rest2 | read"], RP["max | ignored"]),
    "rule, ignored": change(RP["rest2 | ignored"], RP["max | ignored"]),
    "rule, used": change(RP["rest2 | read"], RP["max | read"]),
    "silence, maximum": change(RP["max | read"], RP["max | ignored"]),
    "silence, resting": change(RP["rest2 | read"], RP["rest2 | ignored"]),
    "complete": change(YP["MONTY"], RP["rest2 | read"]),
    "all": change(YP["MONTY"], RP["max | ignored"]),
    "silence, complete maximum": change(YP["MONTY, maximum rule"], MP["maximum rule, silence ignored"]),
}
js(
    "f5",
    methods=list(g.index),
    neural=[m for m in g.index if m in V.NN],
    change=[None if m == "MONTY" else [ch[m][k] for k in ("ch", "lo", "hi")] for m in g.index],
    change2=[None if m not in ch2 else [ch2[m][k] for k in ("ch", "lo", "hi")] for m in g.index],
    change3=[None if m not in ch3 else [ch3[m][k] for k in ("ch", "lo", "hi")] for m in g.index],
    dom=info.domain.tolist(),
    one=one_,
    wins=int((a < same[one_]).sum()),
    n=len(a),
    netdom=[netdom[k] for k in red.index],
    nets=list(red.index),
    two=tb,
)
G = lambda r_, ms=None: geo(mt[(mt.rule == r_) & (mt.method.isin(ms) if ms is not None else True)]).to_dict("index")
T3.update(
    geo=g.to_dict("index"),
    geo_same=G("resting", ["MONTY", "Balanced filter"] + full),
    geo_high=G("maximum", ["MONTY", "Balanced filter"]),
    geo_more=G("resting, more networks"),
    geo_other=G("resting, other networks only"),
    ch=ch,
    ch2=ch2,
    ch3=ch3,
    red=red.to_dict(),
    red1=red1.to_dict(),
    first=int((a < P.min(axis=1)).sum()),
    firstsame=int((a < same[[m for m in full]].min(axis=1)).sum()),
    full=full,
    two=tb,
    hi=change(S("MONTY", "maximum"), P["Truncated Kalman"]),
    hirest=change(a, S("MONTY", "maximum")),
    base_hi=change(S("Balanced filter", "resting"), P["Truncated Kalman"]),
    base_same=change(S("Balanced filter", "resting"), same[one_]),
    belowone={m: int((P[m] < 1).sum()) for m in P},
    monty1=int((a < 1).sum()),
    msgonly=change(YP["message only"], same[one_]),
    rmse={
        r_: mt[mt.rule == r_].groupby(["method", "domain"]).rmse.mean().unstack().to_dict("index")
        for r_ in ("resting", "maximum")
    },
    mae={
        r_: mt[(mt.rule == r_) & (mt.domain == "PM2.5")].groupby("method").mae.mean().to_dict()
        for r_ in ("resting", "maximum")
    },
    netbest=Ln.idxmin(axis=1).to_dict(),
    neterr=dict(monty=np.exp(La).to_dict(), best=np.exp(Ln.min(axis=1)).to_dict()),
    nethigh=np.exp(np.log(S("MONTY", "maximum")).groupby(info.net).mean()).to_dict(),
)
Ls = np.log(same[[m for m in full if m in V.CL or len(full) == 20]]).groupby(info.net).mean()
T3["neterr"]["same"] = np.exp(Ls.min(axis=1)).to_dict()
T3["netsame"] = Ls.idxmin(axis=1).to_dict()
ns = [m for m in same if m not in full]
if ns:
    ids = same[ns].dropna().index
    T3["geo31"] = geo(
        mt[(mt.rule == "resting") & mt.i.isin(ids) & mt.method.isin(ns + ["MONTY", "Truncated Kalman"])]
    ).to_dict("index")
lg = []
for f_ in sorted(glob.glob(C + "/neural_long/*.npz")):
    i, m, _ = os.path.basename(f_)[:-4].split("_")
    i = int(i)
    e, z, T = ep(i)
    M = z["rep"]
    H = np.repeat(T.max(1)[:, None], T.shape[1], 1)
    ref = np.sqrt(((z["c_Profile"] - T) ** 2).mean())
    f2 = lambda P: float(np.sqrt(((np.where(M, T, np.minimum(P, H)) - T) ** 2).mean()) / ref)
    lg.append(
        dict(
            i=i,
            m=m,
            short=f2(np.load(f"{C}/neural_maximum/{i:03d}_{m}_0.npz")["P"].astype(float)),
            long=f2(np.load(f_)["P"].astype(float)),
        )
    )
lg = pd.DataFrame(lg)
ids = lg.i.unique()
gd = lambda v: float(np.exp(np.log(v).groupby(info.domain[v.index]).mean().mean()))
T3["long"] = dict(
    n=len(ids),
    better=int((lg.long < lg.short).sum()),
    of=len(lg),
    **{f"{m} {c}": gd(q.set_index("i")[c]) for m, q in lg.groupby("m") for c in ("short", "long")},
    tk=gd(P["Truncated Kalman"][ids]),
    monty=gd(a[ids]),
)

# 6 conditions ----------------------------------------------------------------------------------------------------------
s0 = rd("compared_cond")
tk = rd("truncated_conditions")
s0 = s0[(s0.study != "loss") & ~s0.m.isin(["MONTY", "Truncated Kalman"])]
s1 = rd("loss_test")
s1 = s1[~s1.m.isin(["MONTY", "Truncated Kalman"])]
yc = rd("monty_cond")
s = pd.concat([s0, s1, yc, tk[tk["mode"] == "cond"]])
key = ["MONTY", "Truncated Kalman", "Robust Kalman", "Extra Trees"]
b0 = yc[(yc.study == "k") & (yc.x == 1) & (yc.m == "MONTY")].set_index("i")["all"]
s["r"] = s["all"] / s.i.map(b0)
sub = json.load(open(C + "/sub_index.json"))
cur = {}


def cc(q):
    v = q.set_index("i").r
    v.index = [sub[k] for k in v.index]
    return err(v)


for st, order in (("k", [1, 2, 3, 5]), ("loss", [0, 0.1, 0.2, 0.3, 0.5]), ("days", [3, 5, 7, 10, 14])):
    for m in key + (["in turn"] if st == "k" else []):
        cur.setdefault(st, {})[m] = [
            cc(
                s[(s.study == "k") & (s.x == 1) & (s.m == m)]
                if x0 in (0, 14)
                else s[(s.study == st) & np.isclose(s.x, x0) & (s.m == m)]
            )
            for x0 in order
        ]
hd = pd.concat([rd("monty_heard").query("m != 'Truncated Kalman'"), tk[tk["mode"] == "heard"]])
hd["r"] = hd["all"] / hd.i.map(b0)
for kd in ("hour", "day"):
    for m in key:
        cur.setdefault("heard " + kd, {})[m] = [
            cc(hd[(hd.study == ("none" if x0 == 0 else kd)) & np.isclose(hd.x, x0) & (hd.m == m)])
            for x0 in (0, 0.05, 0.1, 0.2, 0.3)
        ]
f = pd.concat(
    [
        rd("compared_fault").query("m not in ('MONTY', 'Truncated Kalman')").assign(study="high"),
        rd("monty_fault").query("m != 'Truncated Kalman'"),
        tk[tk["mode"] == "fault"],
    ]
)
fb = f[(f.study == "high") & (f.x == 0) & (f.h == 2) & (f.m == "MONTY")].set_index("i")["all"]
f["r"] = f["all"] / f.i.map(fb)
fault = {
    f"{k} {m} {h}": [
        cc(f[(f.study == k) & (f.x == x0) & (f.h == h) & (f.m == m)])
        for x0 in ((0, 1, 2, 4) if k == "high" else (1, 2, 4))
    ]
    for m in key
    for k, h in (("high", 2), ("high", 6), ("low", 2), ("stuck", 2))
}
o2 = f[f.study == "maximum rule"]
fault["MONTY maximum"] = [cc(o2[o2.x == x0]) for x0 in (0, 1, 2, 4)]
zs = rd("monty_size")
zz = rd("robin_size")
zs["r"] = zs["all"] / zs.ref
zz["r"] = zz["all"] / zz.ref
big = zs[zs.n == 160].i.unique()
size = {}
for m, q in (
    ("MONTY", zs[zs.m == "MONTY"]),
    ("in turn", zs[zs.m == "in turn"]),
    ("Truncated Kalman", tk[tk["mode"] == "size"].assign(r=lambda q: q["all"] / q.ref)),
    ("robin trusting", zz[zz.m == "robin trusting"]),
):
    size[m] = dict(
        mean=q[q.i.isin(big)].groupby("n").r.apply(gm).tolist(),
        single=[v.sort_values("n").r.tolist() for _, v in q.groupby("i")],
        all=q.groupby("n").r.apply(gm).tolist(),
    )
gw = pd.concat([rd("monty_grow").query("m != 'Truncated Kalman'"), tk[tk["mode"] == "grow"]])
gw["r"] = gw["all"] / gw.ref
big = gw[gw.n == 160].i.unique()
grow = {m: q[q.i.isin(big)].groupby("n").r.apply(gm).tolist() for m, q in gw.groupby("m")}
lo = pd.concat([rd("monty_long").query("m != 'Truncated Kalman'"), tk[tk["mode"] == "long"]])
lo["r"] = lo["all"] / lo.ref
long = {
    m: [
        float(np.exp(np.log(q[q.month == k].groupby(["domain", "net"]).r.apply(gm)).groupby("domain").mean().mean()))
        for k in range(1, 7)
    ]
    for m, q in lo.groupby("m")
}
longd = {
    m: {
        d: [gm(q[(q.month == k) & (q.domain == d)].groupby("net").r.apply(gm)) for k in range(1, 7)]
        for d in q.domain.unique()
    }
    for m, q in lo.groupby("m")
}
hm = pd.DataFrame(dict(rest=a, high=S("MONTY", "maximum")))
rc = (hm.rest / hm.high - 1) * 100
js(
    "f6",
    sizes=[10, 20, 40, 80, 160],
    curves=cur,
    fault=fault,
    size=size,
    grow=grow,
    long=long,
    rest={k: rc[info.domain == k].tolist() for k in ORDER},
    restm={k: (gm((hm.rest / hm.high)[info.domain == k]) - 1) * 100 for k in ORDER},
    restwins=int((rc < 0).sum()),
)
T3.update(
    longabs={
        m: {
            d: [gm(q[(q.month == k) & (q.domain == d)].groupby("net")["all"].apply(gm)) for k in range(1, 7)]
            for d in q.domain.unique()
        }
        for m, q in lo.groupby("m")
    },
    longdom=longd,
    nlong=[int(lo.groupby(["i", "net"]).ngroups), int(lo.net.nunique())],
)

# 7 maps ----------------------------------------------------------------------------------------------------------
BASE = "Truncated Kalman"
for q_, (I, dom, name, f_) in enumerate(
    [
        (39, "PM2.5", "Eindhoven", np.expm1),
        (65, "Temperature", "Antwerp region", lambda x: x),
        (48, "Traffic", "San Francisco Bay", lambda x: -x),
    ]
):
    e, z, T = ep(I)
    q, c_ = rest(I)
    M = q["rep"]
    hi = q["hi"].astype(float)
    MO = q["P"].astype(float)
    BA = c_[BASE].astype(float)
    sd = q["sd"].astype(float) * float(q["cal"])
    pos = np.asarray(e["pos"], float)
    pos = pos - (pos.max(0) + pos.min(0)) / 2
    rm = lambda P: np.sqrt((((P - T) * ~M) ** 2).sum(0) / np.maximum((~M).sum(0), 1))
    pr = rm(c_["Profile"].astype(float))
    sh = M.mean(0)
    er = rm(MO)
    cc_ = np.where(sh <= max(0.02, np.sort(sh)[2]))[0]
    s_ = cc_[np.argsort(er[cc_])[len(cc_) // 2]]
    a_ = slice(24 * 21, 24 * 35)
    zq = norm.ppf(0.95)
    put(
        f"f7{q_}",
        pos=pos,
        V=np.array([f_(T).mean(0), rm(BA) / pr, rm(MO) / pr]),
        truth=f_(T[a_, s_]),
        monty=f_(MO[a_, s_]),
        base=f_(BA[a_, s_]),
        lo=f_((MO - zq * sd)[a_, s_]),
        hi=f_(np.minimum(MO + zq * sd, hi)[a_, s_]),
    )
    X = np.asarray(e["X"], float)
    js(
        f"f7{q_}",
        name=name,
        dom=dom,
        base=BASE,
        ring=int(np.argmax(z["rep"].mean(0))),
        share=float(sh[s_] * 100),
        sensor=int(s_),
        med=[float(np.median(rm(BA) / pr)), float(np.median(rm(MO) / pr))],
        hot=[float(X[: e["D"], s_].max()), int((T[a_, s_].reshape(14, 24).max(1) > X[: e["D"], s_].max()).sum())],
    )
R_ = []
for i in range(len(TS)):
    e, z, T = ep(i)
    q, c_ = rest(i)
    M = q["rep"]
    b = c_["Profile"].astype(float)
    b = z["c_Profile"].astype(float)
    rm = lambda P: np.sqrt((((P.astype(float) - T) * ~M) ** 2).sum(0) / np.maximum((~M).sum(0), 1))
    p0 = rm(np.asarray(b))
    s_ = q["sd"].astype(float) * float(q["cal"])
    zq = norm.ppf(0.95)
    cvr = ((np.abs(T - np.minimum(q["P"], q["hi"])) <= zq * s_) & ~M).sum(0) / np.maximum((~M).sum(0), 1)
    R_.append(
        pd.DataFrame(
            dict(
                i=i,
                net=e["net"],
                domain=e["domain"],
                share=M.mean(0) * 100,
                MONTY=rm(q["P"]) / p0,
                cov=cvr * 100,
                **{k: rm(c_[k]) / p0 for k in ("Truncated Kalman", "Extra Trees", "Kalman filter")},
            )
        )
    )
R_ = pd.concat(R_)
R_["bin"] = pd.cut(R_.share, [-1, 0.5, 2, 5, 10, 100], labels=False)
by = {
    m: [float(np.exp(np.log(q[m]).groupby(q.domain).mean().mean())) for _, q in R_.groupby("bin")]
    for m in ("MONTY", "Truncated Kalman", "Extra Trees", "Kalman filter")
}
js(
    "f7",
    by=by,
    n=[int(x) for x in R_.groupby("bin").size()],
    cov=[float(q["cov"].groupby(q.domain).mean().mean()) for _, q in R_.groupby("bin")],
    total=len(R_),
)
T3["share"] = dict(by=by, n=J["f7"]["n"], cov=J["f7"]["cov"])

# 8 uncertainty and use ---------------------------------------------------------------------------------------------
lev = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
cov = {}
bi = {}
X_, Y_, Z_ = [], [], []
for i in range(len(TS)):
    e, z, T = ep(i)
    q, c_ = rest(i)
    u = ~q["rep"]
    hi = q["hi"].astype(float)
    g_ = float(q["cal"])
    ref = np.sqrt(((c_["Profile"] - T)[u] ** 2).mean())
    for n, P_, s_ in [("MONTY", q["P"], q["sd"] * g_)] + [
        (k, c_[k], c_["sd_" + k]) for k in ("Truncated Kalman", "Kalman filter")
    ]:
        P_, s_ = P_.astype(float), s_.astype(float)
        a_ = np.abs(T - np.minimum(P_, hi))[u] / np.maximum(s_[u], 1e-9)
        cov.setdefault(n, {}).setdefault(e["domain"], []).append([(a_ <= norm.ppf(0.5 + l / 2)).mean() for l in lev])
        if n == "MONTY":
            er = np.abs(T - np.minimum(P_, hi))[u] / ref
            sg = s_[u] / ref
            k_ = np.argsort(sg)
            bi.setdefault(e["domain"], []).append(
                [(sg[k].mean(), np.sqrt((er[k] ** 2).mean())) for k in np.array_split(k_, 10)]
            )
    if e["domain"] == "PM2.5":
        dd = lambda a: np.expm1(a.astype(float))[: len(a) // 24 * 24].reshape(-1, 24, a.shape[1]).mean(1)
        X_.append((dd(T) > 15).mean(1))
        Y_.append((dd(q["P"]) > 15).mean(1))
        Z_.append((dd(c_["Truncated Kalman"]) > 15).mean(1))
x, y, w_ = (np.concatenate(k) * 100 for k in (X_, Y_, Z_))
bn = [-1, 1e-9, 20, 40, 60, 80, 99.99, 100]
md = lambda y: [
    [
        float(x[(x > a) & (x <= b)].mean()),
        float(np.median(y[(x > a) & (x <= b)])),
        float(np.quantile(y[(x > a) & (x <= b)], 0.25)),
        float(np.quantile(y[(x > a) & (x <= b)], 0.75)),
    ]
    for a, b in zip(bn[:-1], bn[1:])
]
rs = mt[(mt.rule == "resting") & mt.method.isin(["MONTY"] + V.CL)]
gc = geo(rs, "crps").sort_values("All")
t5 = mt[mt.rule == "resting"].groupby(["method", "domain"]).top5.mean().unstack()[ORDER]
t5m = mt[mt.rule == "maximum"].groupby(["method", "domain"]).top5.mean().unstack()[ORDER]
mm = ["MONTY", "Truncated Kalman", "Extra Trees", "Kriging", "Profile"]
rgx = np.random.default_rng(0)
put("f8", lev=lev * 100, x=x, y=y)
js(
    "f8",
    cov={n: (np.mean([np.mean(v, 0) for v in cov[n].values()], 0) * 100).tolist() for n in cov},
    covd={k: (np.mean(v, 0) * 100).tolist() for k, v in cov["MONTY"].items()},
    bins={k: np.mean(v, 0).tolist() for k, v in bi.items()},
    crps={m: float(gc.All[m]) for m in gc.index[:6]},
    md=md(y),
    mdb=md(w_),
    days=len(x),
    top5={m: t5.loc[m].to_dict() for m in mm},
)
T3.update(
    top5=t5.to_dict("index"),
    top5max=t5m.to_dict("index"),
    over={
        r_: mt[(mt.domain == "PM2.5") & (mt.rule == r_)].groupby("method").over.mean().to_dict()
        for r_ in ("resting", "maximum")
    },
    cov={n: {k: np.round(np.mean(v, 0) * 100, 1).tolist() for k, v in cov[n].items()} for n in cov},
    crps=gc.to_dict("index"),
    corr=float(np.corrcoef(x, y)[0, 1]),
)

# 9 inside the receiver -----------------------------------------------------------------------------------------------
e, z, T = ep(20)
q, c_ = rest(20)
sm = lambda x, k=24: pd.Series(x).rolling(k, min_periods=1, center=True).mean().values
al = lambda P: np.sqrt(sm(((P - T) ** 2).mean(1)))
er = [
    al(ceil(np.load(f"{C}/truncated/020.npz")["Pmax"].astype(float), T, z["rep"])),
    al(ceil(q["Pmax"].astype(float), T, z["rep"])),
    al(q["P"].astype(float)),
]
w = q["wmax"].mean(1)
SS = np.stack([sm(w[:, k], 12) for k in range(6)])
SS = SS / SS.sum(0) * 100
wd = {}
for i in range(len(TS)):
    wd.setdefault(info.domain[i], []).append(rest(i)[0]["w"].mean((0, 1)))
gb = json.load(open(C + "/truncation.json"))
p = rd("compared_parts")
p["rel"] = p["all"] / p.ref
pv = p.pivot_table(index="i", columns="v", values="rel")
pv["filter, no silence"] = RP["rest2 | ignored"]
one1 = np.exp(np.log(YP[["seed 0", "seed 1", "seed 2"]]).mean(axis=1))
ref1 = YP["seed 0"]
PA = {
    "silence": change(YP["silence ignored"], one1),
    "filters": change(YP["message only"], one1),
    "learned weights": change(YP["constant weights"], YP["MONTY"]),
    "equal weights": change(YP["equal weights"], YP["MONTY"]),
    "correction": change(YP["weights only"], YP["MONTY"]),
    "balanced only": change(YP["balanced"], YP["MONTY"]),
}
PF = {
    k: change(pv[v], pv["filter"])
    for k, v in (
        ("silence", "filter, no silence"),
        ("link in time", "filter, no link"),
        ("limits", "filter, no limits"),
        ("residual", "filter, no residual"),
        ("weekend", "filter, no weekend"),
        ("one pass", "filter, one pass"),
        ("transform", "filter, no transform"),
    )
}
c3 = lambda d: [d["ch"], d["lo"], d["hi"]]
put("f9", err=er, S=SS, gibbs=[[a[k] for a in gb] for k in ("none", "alone", "one", "ep")])
js(
    "f9",
    wd={k: (np.mean(v, 0) * 100).tolist() for k, v in wd.items()},
    mce=float(np.median([a["mce"] for a in gb])),
    rows=[
        ("silence", c3(PA["silence"])),
        ("estimators", c3(PA["filters"])),
        ("weights", c3(PA["learned weights"])),
        ("correction", c3(PA["correction"])),
        ("silence", c3(PF["silence"])),
        ("link", c3(PF["link in time"])),
        ("limits", c3(PF["limits"])),
        ("residual", c3(PF["residual"])),
        ("weekend", c3(PF["weekend"])),
    ],
)
T3.update(
    parts=PA,
    partsfilter=PF,
    partsdom=geo(Y.rename(columns={"v": "method"})).to_dict("index"),
    partsfdom=np.exp(np.log(pv).groupby(info.domain).mean().T[ORDER]).to_dict("index"),
    gibbs={k: float(np.median([a[k] for a in gb])) for k in gb[0]},
    const=json.load(open(C + "/const.json")),
    bristol=dict(first=float(np.sort(z["rep"].mean(0))[-1])),
)
q_ = pd.Series({i: str(pd.Timestamp(e["t0"]).to_period("Q")) for i, e in enumerate(TS)})
T3["cluster"] = {}
for k_, l_ in (
    ("max", np.log(a / P["Truncated Kalman"])),
    ("same", np.log(a / same["Truncated Kalman"])),
):  # networks with equal weight, and a bootstrap that draws periods of the same quarter together
    g_ = [[l_[(info.domain == d) & (q_ == v)].values for v in sorted(q_[info.domain == d].unique())] for d in ORDER]
    rq = np.random.default_rng(0)
    b_ = [
        np.mean([np.concatenate([v[z_] for z_ in rq.integers(0, len(v), len(v))]).mean() for v in g_])
        for _ in range(4000)
    ]
    T3["cluster"][k_] = [
        (np.exp(l_.groupby(info.net).mean().mean()) - 1) * 100,
        *((np.exp(np.quantile(b_, [0.025, 0.975])) - 1) * 100),
    ]
T3["single3"] = float(np.exp(np.mean([np.log(err(YP[f"seed {k}"])[0]) for k in range(3)])))
FW = jl(C + "/variants_0.jsonl")
FW["rel"] = FW["all"] / FW.ref
fw = FW.pivot_table(index="i", columns="v", values="rel")
T3["few"] = {
    v: {
        **{d: gm(fw[v][info.domain == d]) for d in ORDER},
        "All": err(fw[v])[0],
        "ch": change(fw[v], one1),
        "gain": change(YP["MONTY"], fw[v]),
    }
    for v in fw
}
mxc = pd.read_csv(C + "/highest_error.csv")
T3["mxc"] = mxc.groupby(["m", "domain"]).mxc.mean().groupby("m").mean().to_dict()
OUT["json"] = np.array(json.dumps(J))
np.savez_compressed(
    RES + "/figure_data.npz",
    **{k: (v.astype("f4") if v.dtype == float and v.size > 3000 else v) for k, v in OUT.items()},
)
json.dump(T3, open(RES + "/table_data.json", "w"))
print(len(OUT), "arrays")
