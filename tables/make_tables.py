"""LaTeX rows of all tables and the numbers in the text: python make_tables.py
Writes one file per table and numbers.json into work/results/tables."""

import json, os, sys, glob, numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"))
from data import *
import evaluate as V

F = RES + "/"
os.makedirs(RES + "/tables", exist_ok=True)
T = json.load(open(F + "table_data.json"))
J = json.loads(str(np.load(F + "figure_data.npz")["json"]))
D5 = ORDER
DA = D5 + ["All"]
O = {}
NM = {"Balanced filter": "Single filter", "Temporal MF": "Temporal factors"}
nm = lambda m: NM.get(m, m)
S = lambda v, k=1: ("$-$" if round(v, k) < 0 else "") + f"{abs(v):.{k}f}"


def mark(v, best, k=3):
    s = f"{v:.{k}f}"
    return s


def block(geo, ch, order, best=None):
    return [
        " & ".join(
            [nm(m)]
            + [mark(geo[m][d], best[d]) if best else f"{geo[m][d]:.3f}" for d in DA]
            + (
                [f"{S(ch[m]['ch'])} [{S(ch[m]['lo'])}, {S(ch[m]['hi'])}]", str(ch[m]["pw"]), str(ch[m]["wins"])]
                if ch.get(m)
                else [""] * 3
            )
        )
        + " \\\\"
        for m in order
    ]


M = pd.read_csv(F + "metrics.csv")
info = M.drop_duplicates("i").set_index("i")


def gmean(q, key="method"):
    g = np.exp(q.assign(l=np.log(q.rel)).groupby([key, "domain"]).l.mean().unstack()[D5])
    g["All"] = np.exp(np.log(g[D5]).mean(axis=1))
    return g.to_dict("index")


geo = T["geo"]
order = sorted([m for m in geo if m not in ("MONTY", "Balanced filter")], key=lambda m: geo[m]["All"])
best = {d: min(geo[m][d] for m in geo) for d in DA}
O["full"] = "\n".join(block(geo, {**T["ch"], "Balanced filter": None}, ["MONTY", "Balanced filter"] + order, best))
O["first"] = str(T["first"])
# same messages
gs = T["geo_same"]
full = T["full"]
cl = sorted(full, key=lambda m: gs[m]["All"])
part = [m for m in T["ch2"] if m not in full and m != "Balanced filter"]
best = {d: min(g[d] for g in gs.values()) for d in DA}
rows = block(gs, T["ch2"], ["MONTY", "Balanced filter"] + cl, best)
nown = 77
if part:
    g31 = T["geo31"]
    part = sorted(part, key=lambda m: g31[m]["All"])
    b31 = {d: min(g[d] for g in g31.values()) for d in DA}
    rows += ["\\midrule", " & " * 8 + "31 periods & 31 networks\\\\", "\\midrule"] + block(
        g31, T["ch2"], ["MONTY"] + part, b31
    )
    nown = 31
O["same"] = "\n".join(rows)
O["nown"] = str(nown)
O["samebest"] = {d: min(cl, key=lambda m: gs[m][d]) for d in DA}


def holm(p):
    """p-values of a family of tests, adjusted by the method of Holm"""
    q = sorted(p, key=p.get)
    a = np.maximum.accumulate([min(1.0, p[m] * (len(q) - k)) for k, m in enumerate(q)])
    return dict(zip(q, a))


# largest adjusted p-value of the Wilcoxon signed-rank tests against the 20 compared methods, with the networks as units
O["pmax"] = {
    k: max(holm({m: v["p"] for m, v in T[k].items() if m != "Balanced filter"}).values()) for k in ("ch", "ch2")
}
# neural methods with more training
L = []
own = T.get("geo31") or gs
for m in sorted(T["geo_more"], key=lambda m: T["geo_more"][m]["All"]):
    for k, (n, g) in enumerate(
        (("own network", own[m]), ("other networks", T["geo_other"][m]), ("both", T["geo_more"][m]))
    ):
        L.append(
            " & ".join(
                [m if k == 0 else "", n]
                + [f"{g[d]:.3f}" for d in DA]
                + [f"{S(T['ch3'][m]['ch'])} [{S(T['ch3'][m]['lo'])}, {S(T['ch3'][m]['hi'])}]" if k == 2 else ""]
            )
            + " \\\\"
        )
pm = T["partsdom"]["message only"]
al = lambda q: float(np.exp(np.mean([np.log(q[d]) for d in D5])))
L.append(
    " & ".join(
        ["Recurrent network", "other networks"]
        + [f"{pm[d]:.3f}" for d in D5]
        + [
            f"{al(pm):.3f}",
            f"{S(T['ch3']['Recurrent network']['ch'])} [{S(T['ch3']['Recurrent network']['lo'])}, {S(T['ch3']['Recurrent network']['hi'])}]",
        ]
    )
    + " \\\\"
)
L.append("\\midrule")
L.append(
    " & ".join(
        ["Single filter", "own network"]
        + [f"{gs['Balanced filter'][d]:.3f}" for d in DA]
        + [
            f"{S(T['ch2']['Balanced filter']['ch'])} [{S(T['ch2']['Balanced filter']['lo'])}, {S(T['ch2']['Balanced filter']['hi'])}]"
        ]
    )
    + " \\\\"
)
L.append(" & ".join(["MONTY", "both"] + [f"{gs['MONTY'][d]:.3f}" for d in DA] + [""]) + " \\\\")
WD = T["few"]
wr = [(n, t) for n, t in (("iTransformer, width 128", "iTransformer128s0"), ("GRIN, width 48", "GRIN48s0")) if t in WD]
L[-3:-3] = [
    " & ".join(
        [n if k == 0 else "", c]
        + [f"{WD[q][d]:.3f}" for d in DA]
        + [f"{S(WD[q]['gain']['ch'])} [{S(WD[q]['gain']['lo'])}, {S(WD[q]['gain']['hi'])}]" if k else ""]
    )
    + " \\\\"
    for n, t in wr
    for k, (c, q) in enumerate((("other networks", t + " other"), ("both", t)))
]
O["more"] = "\n".join(L)
O["bestmore"] = min(T["geo_more"][m]["All"] for m in T["geo_more"])
O["balanced"] = gs["Balanced filter"]["All"]
# rmse
R = T["rmse"]
ok = ["MONTY"] + order
mae = {**T["mae"]["maximum"], "MONTY": T["mae"]["resting"]["MONTY"]}
val = {m: {**(R["resting"] if m == "MONTY" else R["maximum"])[m], "mae": mae[m]} for m in ok}
dec = dict(zip(D5 + ["mae"], (3, 2, 2, 2, 3, 2)))
bb = {d: min(val[m][d] for m in ok) for d in dec}
O["rmse"] = "\n".join(" & ".join([nm(m)] + [mark(val[m][d], bb[d], dec[d]) for d in dec]) + " \\\\" for m in ok)
O["maem"] = f"{mae['MONTY']:.1f}"
O["maeb"] = f"{min(mae[m] for m in order):.1f}"
# domains table of the article
cv = {
    n: M[(M.rule == "resting") & (M.method == n)].groupby("domain").cov90.mean().to_dict()
    for n in ("MONTY", "Truncated Kalman")
}
U = dict(zip(D5, ("log unit", "\\dg", "\\dg", "mph", "peak load")))
DN = dict(zip(D5, ("PM2.5", "Temp.", "Hosp.", "Traffic", "Load")))
L = []
for d in DA:
    m = min(order, key=lambda k: geo[k][d])
    s = O["samebest"][d]
    g = gs["MONTY"][d]
    c = lambda n: f"{cv[n][d]:.1f}" if d != "All" else f"{np.mean(list(cv[n].values())):.1f}"
    if d == "All":
        L.append("\\midrule")
    L.append(
        " & ".join(
            [
                DN.get(d, "All"),
                f"{g:.3f}",
                m,
                f"{geo[m][d]:.3f}",
                S((g / geo[m][d] - 1) * 100),
                f"{gs[s][d]:.3f}",
                S((g / gs[s][d] - 1) * 100),
            ]
            + ([U[d], f"{val[m][d]:.{dec[d]}f}", f"{val['MONTY'][d]:.{dec[d]}f}"] if d != "All" else ["", "", ""])
            + [c("MONTY"), c("Truncated Kalman")]
        )
        + " \\\\"
    )
O["domains"] = "\n".join(L)
red = lambda a, b: f"{(1 - a / b) * 100:.0f}"
bh = min(order, key=lambda m: geo[m]["All"])
O["redbest"] = red(gs["MONTY"]["All"], geo[bh]["All"])
O["redsame"] = red(gs["MONTY"]["All"], gs[cl[0]]["All"])
O["recv"] = red(T["geo_high"]["MONTY"]["All"], geo["Truncated Kalman"]["All"])
O["rulegain"] = red(gs["Truncated Kalman"]["All"], geo["Truncated Kalman"]["All"])
O["hosp"] = red(gs["MONTY"]["Hospital"], min(geo[m]["Hospital"] for m in order))
O["cov90"] = f"{np.mean(list(cv['MONTY'].values())):.0f}"
O["covh"] = f"{cv['MONTY']['Hospital']:.0f}"
O["over"] = f"{T['over']['resting']['MONTY']:.1f}"
O["overt"] = f"{T['over']['resting']['Truncated Kalman']:.1f}"


# networks
def span(q):
    n = [len(e["names"]) for e in q]
    m = sorted(pd.Timestamp(e["t0"]).strftime("%Y-%m") for e in q)
    r = lambda a, b, s: f"{a}" if a == b else f"{a}{s}{b}"
    return [str(len(q)), r(min(n), max(n), "--"), r(m[0], m[-1], " to ")]


DS = {"PM2.5": "PM2.5", "Temperature": "Temp.", "Hospital": "Hosp.", "Traffic": "Traffic", "Load": "Load"}
E = T["neterr"]
SH = {
    "WOW R1 (51.1N 4.2E)": "Region of Antwerp",
    "WOW R2 (51.1N 5.3E)": "51.1\\textdegree N, 5.3\\textdegree E",
    "WOW R3 (52.0N 5.5E)": "52.0\\textdegree N, 5.5\\textdegree E",
    "UMC Freiburg": "Freiburg hospital",
    "PEMS-BAY": "San Francisco Bay Area",
    "Clients B": "Customers, test half",
}
L = []
for d in D5:
    for k in sorted({e["net"] for e in TS if e["domain"] == d}):
        c = [DS[d], SH.get(k, k)] + span([e for e in TS if e["net"] == k])
        m, b, sm, hg = E["monty"][k], E["best"][k], E["same"][k], T["nethigh"][k]
        L.append(
            " & ".join(
                c
                + [
                    f"{m:.3f}",
                    f"{b:.3f}",
                    S((m / b - 1) * 100),
                    nm(T["netbest"][k]),
                    f"{sm:.3f}",
                    S((m / sm - 1) * 100),
                    nm(T["netsame"][k]),
                    f"{hg:.3f}",
                    S((m / hg - 1) * 100),
                ]
            )
            + " \\\\"
        )
O["nets"] = "\n".join(L)
L = []
PT, DP = (pickle.load(open(f"{C}/{f}.pkl", "rb")) for f in ("pretrain", "design"))
ND = {"Freiburg": "Freiburg (streets)", "METR-LA": "Los Angeles", "Clients A": "Electricity customers, design half"}
for d in ("PM2.5", "Temperature", "Traffic", "Load"):
    for k in sorted({e["net"] for e in PT if e["domain"] == d}):
        c = span([e for e in PT + DP if e["net"] == k])
        L.append(
            " & ".join(
                [
                    DS[d],
                    ND.get(k, k),
                    str(sum(e["net"] == k for e in PT)),
                    str(sum(e["net"] == k for e in DP)),
                    c[1],
                    c[2],
                ]
            )
            + " \\\\"
        )
O["design"] = "\n".join(L)
O["bestsame"] = "all 20 compared methods" if not part else "the nine classical methods"
# messages
FN = dict(steady="balanced", trusting="high trust", wary="low trust")
RL = (
    [
        ("max | ignored", "Maximum, silence ignored"),
        ("max | ignored, low trust", "Maximum, silence ignored"),
        ("max | read", "Maximum"),
        ("rest2 | ignored", "MONTY, silence ignored"),
    ]
    + [(f"rest{h} | read", f"Rest of {h}~h" if h != 2 else "MONTY (rest of 2~h)") for h in (1, 2, 3, 6, 12, 24)]
    + [
        ("c rest2 exc 0.5", "MONTY, repeated after a rise"),
        ("robin", "Round robin"),
        ("mean", "Network mean"),
        ("pc", "First principal component"),
    ]
)
cfg = {
    **T["cfg"],
    "c rest2 exc 0.5": "steady",
    "max | ignored": "steady",
    "max | ignored, low trust": "wary",
    "rest2 | ignored": "steady",
}
Q = T["rules"]
MK = {
    "c rest2 exc 0.5": "exception | single",
    "robin": "robin | single",
    "mean": "mean | single",
    "pc": "component | single",
}
mxs = lambda k: (
    T["msgs"]["maximum, ignored | single"]["mx"]
    if k == "max | ignored"
    else (
        T["mxc"]["max | ignored"]
        if k == "max | ignored, low trust"
        else T["mxc"][k] if k in T["mxc"] else T["msgs"][MK[k]]["mx"]
    )
)
L = [
    " & ".join([n, FN.get(cfg.get(k), "linear")] + [f"{Q[k][d]:.3f}" for d in DA] + [f"{mxs(k) + 0.:.3f}"]) + " \\\\"
    for k, n in RL
]
row = (
    lambda n, r, k: " & ".join(
        [n, r]
        + [f"{T['msgs'][k]['dom'][d]:.3f}" for d in D5]
        + [f"{T['msgs'][k]['err'][0]:.3f}", f"{T['msgs'][k]['mx'] + 0.:.3f}"]
    )
    + " \\\\"
)
L[10:10] = [
    row("MONTY with maximum", "balanced", "both | single"),
    row("Maximum and rest of 2~h", "balanced", "max rest | single"),
]
L += [
    row("Round robin, two readings", "high trust", "robin 2 | single"),
    row("Two principal components", "linear", "components 2 | single"),
    row("Most unusual reading", "balanced", "unusual | single"),
    row("Largest prediction error", "balanced", "error | single"),
]
L.append("\\midrule")
for n, q in (
    ("Maximum, silence ignored", T["more"]["maximum rule, silence ignored"]),
    ("MONTY, silence ignored", T["partsdom"]["silence ignored"]),
):
    L.append(" & ".join([n, "complete"] + [f"{q[d]:.3f}" for d in D5] + [f"{al(q):.3f}", "--"]) + " \\\\")
L += [
    row(n, "complete", k)
    for k, n in (
        ("maximum | complete", "Maximum"),
        ("resting | complete", "MONTY (rest of 2~h)"),
        ("exception | complete", "MONTY, repeated after a rise"),
        ("both | complete", "MONTY with maximum"),
        ("max rest | complete", "Maximum and rest of 2~h"),
        ("robin | complete", "Round robin"),
        ("robin 2 | complete", "Round robin, two readings"),
        ("mean | complete", "Network mean"),
        ("component | complete", "First principal component"),
        ("components 2 | complete", "Two principal components"),
    )
]
O["pc2c"] = f"{T['msgs']['components 2 | complete']['err'][0]:.3f}"
O["pc2s"] = f"{T['msgs']['components 2 | single']['err'][0]:.3f}"
O["pc4c"] = f"{T['parts4']['test_sub|4|components | complete']:.3f}"
O["pc4s"] = f"{T['bits']['components'][3][1]:.3f}"
O["rules"] = "\n".join(L)
O["hit"] = f"{T['hit']['rest'] * 100:.0f}\\%"
ex = T["front"]
O["exc"] = f"{(1 - T['msgs']['exception | complete']['mx'] / T['msgs']['resting | complete']['mx']) * 100:.0f}"
O["exc1"] = [ex["MONTY, exception"], ex["MONTY"], ex["c rest2 exc 0.5"], ex["rest2 | read"], T["hit"]]
O["tod"] = f"{Q['c largest error']['All']:.3f}"
O["todrest"] = f"{Q['rest2 | read']['All']:.3f}"
dq = T["dq"]
sl = T["sil"]
O["dominance"] = "\n".join(
    [" & ".join(["Share of two sensors"] + [f"{v:.0f}" for v in J["f4"]["top2"]]) + " \\\\"]
    + [
        " & ".join([n] + [S(v) for v in l]) + " \\\\"
        for n, l in (
            ("Maximum against round robin", [v[0] for v in dq["max | read"]]),
            ("Resting against round robin", [v[0] for v in dq["rest2 | read"]]),
            ("Maximum against network mean", T["dommean"]),
            ("Silence, maximum rule", sl["max"]),
            ("Silence, resting rule", sl["rest2"]),
        )
    ]
)
# messages of the article, lengths, other domains
mo = T["more"]
pk = T["peaks"]
ci = lambda k: "{:.3f} [{:.3f}, {:.3f}]".format(*k)
ff = T["front"]
fl_ = T["fullmsg"]
J4 = J["f4"]["rules"]
P1 = pd.read_csv(C + "/rules_test.csv")
Mg = T["msgs"]
e2 = lambda k: ci(Mg[k]["err"]) if k else "--"
m2 = lambda k: f"{Mg[k]['mx'] + 0.:.3f}" if k else "--"
MR = [
    ("Maximum", "Nothing", "13", "maximum | single", "maximum | complete", 100.0),
    ("MONTY", "Last two names", "13", "resting | single", "resting | complete", pk["rest2"]["first"] * 100),
    ("MONTY with maximum", "Next sensor in turn", "29", "both | single", "both | complete", 100.0),
    None,
    ("Round robin", "Next sensor in turn", "8", "robin | single", "robin | complete", pk["round robin"]["first"] * 100),
    ("Round robin, two readings", "Next sensor in turn", "16", "robin 2 | single", "robin 2 | complete", None),
    ("Network mean", "Nothing", "8", "mean | single", "mean | complete", None),
    ("First principal component", "Weights of the sensors", "8", "component | single", "component | complete", None),
    (
        "Two principal components",
        "Weights of the sensors",
        "16",
        "components 2 | single",
        "components 2 | complete",
        None,
    ),
    None,
    (
        "Largest prediction error",
        "Model and state of the filter",
        "13",
        "error | single",
        None,
        pk["largest error"]["first"] * 100,
    ),
]
O["messages"] = "\n".join(
    (
        "\\midrule"
        if r is None
        else " & ".join(
            [r[0], r[1], r[2], e2(r[3]), e2(r[4]), m2(r[3]), m2(r[4]), f"{r[5]:.0f}" if r[5] is not None else "--"]
        )
        + " \\\\"
    )
    for r in MR
)
O["bothgain"] = f"{-T['msgch']['both | complete / resting | complete']['ch']:.0f}"
O["msgch"] = T["msgch"]
O["bothred"] = f"{-T['steps']['both']['ch']:.0f}"
O["msgnum"] = {
    k: (round(v["err"][0], 4), round(v["mx"], 3), round(v["mx0"], 3), round(v["hit"], 3)) for k, v in Mg.items()
}
bt = T["bits"]
va = T["bitsall"]
L = []
for k, n, c in (
    ("MONTY", "MONTY", "{} reading"),
    ("both", "MONTY with maximum", "{} readings"),
    ("robin", "Round robin", "{} reading"),
    ("components", "Components", "{} component"),
):
    for a, q in zip({"components": (1, 2, 3, 4), "both": (3,), "robin": (1, 2, 3, 4, 5)}.get(k, (1, 2, 3, 5)), bt[k]):
        L.append(
            " & ".join(
                [
                    n if a == 1 or k == "both" else "",
                    c.format(a) + ("s" if a > 1 and k != "both" else ""),
                    f"{q[0]:.0f}",
                    f"{q[1]:.3f}",
                    f"{q[2] + 0.:.3f}",
                ]
            )
            + " \\\\"
        )
    L.append("\\midrule")
for j, x in enumerate(
    ("1/6", "1/4", "2/6", "2/4", "2/3", "3/4", "3/3", "4/3", "3/2", "4/2", "3/1", "4/1", "8/6", "8/3", "8/2")
):
    a, b = x.split("/")
    q = va[x]
    L.append(
        " & ".join(
            [
                "All readings" if j == 0 else "",
                f"{a} bit{'s' if a != '1' else ''}, " + ("each hour" if b == "1" else f"once in {b}~h"),
                f"{q[0]:.0f}",
                f"{q[1]:.3f}",
                f"{q[2]:.3f}",
            ]
        )
        + " \\\\"
    )
O["length"] = "\n".join(L)
O["bitsneed"] = T["bitsneed"]
O["q8"], O["q6"], O["q4"] = (f"{mo[k + ' bits']['All']:.3f}" for k in "864")
qz = pd.read_json(C + "/bits_0.jsonl", lines=True)
O["q8"], O["q6"] = (
    f"{np.exp(np.log(q['all'] / q.ref).groupby(q.domain).mean().mean()):.3f}"
    for q in (qz[qz.bits == 8], qz[qz.bits == 6])
)
O["qsat"] = float(qz.sat.max())
O["q32"] = f"{gs['MONTY']['All']:.3f}"


def lora(n):
    sy = 8 + max(int(np.ceil((8 * (n + 13) - 48 + 44) / 40)) * 5, 0) + 12.25
    return sy * 2**12 / 125e3


L = []
SN = T["snap"]
for n, by, ev, k, k1 in (
    ("MONTY", 2, 1, "resting | complete", "resting | single"),
    ("MONTY with maximum", 4, 1, "both | complete", "both | single"),
    ("Round robin, two readings", 2, 1, "robin 2 | complete", "robin 2 | single"),
):
    L.append(
        " & ".join(
            [
                n,
                str(by),
                str(24 // ev),
                f"{lora(by) * 24 / ev:.1f}",
                f"{Mg[k1]['err'][0]:.3f}",
                f"{Mg[k]['err'][0]:.3f}",
                f"{Mg[k]['mx'] + 0.:.3f}",
            ]
        )
        + " \\\\"
    )
for ev in (2, 3, 4, 6):
    L.append(
        " & ".join(
            [
                f"All readings, once in {ev}~h",
                "30",
                str(24 // ev),
                f"{lora(30) * 24 / ev:.1f}",
                f"{SN[str(ev)][0][0]:.3f}",
                "--",
                f"{SN[str(ev)][1]:.3f}",
            ]
        )
        + " \\\\"
    )
O["airtime"] = "\n".join(L)
BI = T["bias"]
O["bias"] = "\n".join(
    " & ".join([n] + [f"{BI[f'{r} {v}']['All']:.3f}" for r in ("maximum", "resting")]) + " \\\\"
    for n, v in (
        ("Silence ignored", "ignored"),
        ("Expected excess of the named sensor", "expected excess"),
        ("Mean error of each sensor", "offset of each sensor"),
        ("Both corrections", "both corrections"),
        ("Silence used", "silence"),
    )
)
O["peakgain"] = f"{(1 - Mg['resting | complete']['mx'] / Mg['components 2 | single']['mx']) * 100:.0f}"
SPK = T["spike"]
xs = ("0.0", "0.005", "0.01", "0.02")
sr = (
    lambda r: " \\\\\n".join(
        " & ".join([m] + [f"{SPK[f'{r}|{m}|{x}'][0]:.3f}" for x in xs])
        for m in ("MONTY", "Single filter", "Truncated Kalman", "Robust Kalman", "Extra Trees")
    )
    + " \\\\"
)
O["spikes"] = (
    "\\multicolumn{5}{@{}l}{\\textit{Without a check}}\\\\\n"
    + sr("spikes")
    + "\n\\multicolumn{5}{@{}l}{\\textit{Check of the hourly rise at the gateway}}\\\\\n"
    + sr("spikes_check")
)
O["spn"], O["spc"] = (f"{SPK[f'{r}|MONTY|0.01'][1] * 100:.0f}" for r in ("spikes", "spikes_check"))
O["spikecheck"] = f"{(SPK['spikes_check|MONTY|0.01'][0] / SPK['spikes|MONTY|0.0'][0] - 1) * 100:.0f}"
SR = T["stress"]
O["joint"] = "\n".join(
    " & ".join([n] + [f"{SR[k][d]:.3f}" for d in DA]) + " \\\\"
    for n, k in (
        ("MONTY", "MONTY"),
        ("Single filter", "balanced"),
        ("Truncated Kalman", "Truncated Kalman"),
        ("Robust Kalman", "Robust Kalman"),
        ("Extra Trees", "Extra Trees"),
    )
)
O["jointgain"] = (
    f"{(1 - SR['MONTY']['All'] / min(SR[k]['All'] for k in ('Truncated Kalman', 'Robust Kalman', 'Extra Trees'))) * 100:.0f}"
)
O["netmax"], O["netsame"] = (f"{-T['cluster'][k][0]:.0f}" for k in ("max", "same"))
O["qmax"], O["qsame"] = (f"[{S(T['cluster'][k][1])}, {S(T['cluster'][k][2])}]" for k in ("max", "same"))
O["single3"] = f"{T['single3']:.3f}"
td = pd.read_csv(C + "/prediction_error.csv")
g_ = (
    lambda m, q: f"{np.exp(np.log(td[(td.m == m) & np.isclose(td.q, q)].groupby(['domain', 'i']).rel.first()).groupby('domain').mean().mean()):.3f}"
)
O["tod0"], O["tod20"], O["rst0"], O["rst20"] = (
    g_("largest error", 0),
    g_("largest error", 0.2),
    g_("rest", 0),
    g_("rest", 0.2),
)
O["lodot"] = "\n".join(
    " & ".join([n] + [f"{mo[k][d]:.3f}" for d in DA]) + " \\\\"
    for n, k in (("All design networks", "seed 0"), ("Without the tested domain", "other domains"))
)
lo_ = T["lodo"]
O["lodoh"] = f"{(1 - mo['other domains']['Hospital'] / Q['rest2 | read']['Hospital']) * 100:.0f}"
O["lodo"] = f"{lo_['ch']:.0f}"
O["lodoci"] = f"95\\% interval from {lo_['lo']:.1f}\\% to {lo_['hi']:.1f}\\%"
st = T["steps"]
O["silmaxs"] = f"{-st['silence, maximum']['ch']:.0f}"
O["rests"] = f"{-st['rule, used']['ch']:.0f}"
O["gate"] = f"{-st['complete']['ch']:.0f}"
O["more1"] = f"{-max(T['ch3'][m]['ch'] for m in T['ch3']):.0f}"
O["more4"] = f"{-max(T['ch3'][m]['ch'] for m in ('GRIN', 'iTransformer', 'ImputeFormer', 'KITS')):.0f}"
print("more", {m: round(v["ch"], 2) for m, v in T["ch3"].items()})
O["silfull"] = (
    f"{(1 - np.exp(np.mean([np.log(T['partsdom']['MONTY'][d] / T['partsdom']['silence ignored'][d]) for d in D5]))) * 100:.0f}"
)
O["nsmall"] = str(T["nsmall"])
O["steps"] = st
O["msgf"] = {**T["msgfull"], "mean": T["msgmean"]}
# conditions, faults, size, time
f7 = J["f6"]
key = ["MONTY", "Truncated Kalman", "Robust Kalman", "Extra Trees"]
L = []
for st, t, x in (
    ("k", "Readings per hour", [1, 2, 3, 5]),
    ("loss", "Lost messages (\\%)", [0, 10, 20, 30, 50]),
    ("heard hour", "Sensors not heard in an hour (\\%)", [5, 10, 20, 30]),
    ("heard day", "Sensors not heard for a day (\\%)", [5, 10, 20, 30]),
    ("days", "Commissioning days", [3, 5, 7, 10, 14]),
):
    L.append("\\multicolumn{5}{@{}l}{\\textit{%s}}\\\\" % t)
    for k, v in enumerate(x):
        L.append(
            " & ".join(
                [str(v)]
                + [
                    (
                        "{:.2f} [{:.2f}, {:.2f}]"
                        if not (
                            m == "MONTY"
                            and ((st == "k" and v == 1) or (st == "loss" and v == 0) or (st == "days" and v == 14))
                        )
                        else "{:.2f}"
                    ).format(*f7["curves"][st][m][k + ("heard" in st)])
                    for m in key
                ]
            )
            + " \\\\"
        )
O["cond"] = "\n".join(L)
fl = f7["fault"]
L = []
for kd, t, hh in (("high", "Reading too high", (2, 6)), ("low", "Reading too low", (2,)), ("stuck", "Stuck", (2,))):
    L.append("\\multicolumn{5}{@{}l}{\\textit{%s}}\\\\" % t)
    for m in key:
        for h in hh:
            v = [a[0] for a in fl[f"{kd} {m} {h}"]]
            L.append(" & ".join([f"{m}, {h}~h"] + ([""] if kd != "high" else []) + [f"{x:.2f}" for x in v]) + " \\\\")
    if kd == "high":
        L.append(" & ".join(["MONTY receiver, maximum rule"] + [f"{a[0]:.2f}" for a in fl["MONTY maximum"]]) + " \\\\")
O["fault"] = "\n".join(L)
O["f1"] = f"{(fl['high MONTY 2'][1][0] - 1) * 100:.0f}"
O["f4"] = f"{(fl['high MONTY 6'][3][0] - 1) * 100:.0f}"
O["f42"] = fl["high MONTY 2"][3][0]
sz = f7["size"]
gw = f7["grow"]
kk = ("MONTY", "Truncated Kalman", "in turn")
O["size"] = "\n".join(
    [
        " & ".join([str(n), "1", str(max(2, round(n / 15)))] + [f"{sz[k]['mean'][j]:.3f}" for k in kk]) + " \\\\"
        for j, n in enumerate(f7["sizes"])
    ]
    + ["\\midrule"]
    + [
        " & ".join([str(n), str(n // 20), "2"] + [f"{gw[k][j]:.3f}" for k in kk]) + " \\\\"
        for j, n in enumerate((20, 40, 80, 160))
    ]
)
O["long"] = (
    "\n".join(
        " & ".join([DN[d] if k == 0 else "", m] + [f"{v:.3f}" for v in T["longdom"][m][d]]) + " \\\\"
        for d in ("PM2.5", "Load")
        for k, m in enumerate(("MONTY", "Truncated Kalman", "Robust Kalman", "Extra Trees"))
    )
    + "\n\\midrule\n"
    + "\n".join(
        " & ".join([DN[d], "MONTY, RMSE"] + [f"{v:.3f}" for v in T["longabs"]["MONTY"][d]]) + " \\\\"
        for d in ("PM2.5", "Load")
    )
)
O["npm"] = str(T["nlong"][1] - 1)
# coverage and parts
L = []
for n in ("MONTY", "Truncated Kalman", "Robust Kalman", "Kalman filter", "Kriging"):
    q = M[(M.rule == "resting") & (M.method == n)].groupby("domain")[["cov50", "cov90"]].mean()
    for l in (50, 90):
        v = q[f"cov{l}"][D5]
        L.append(" & ".join([n if l == 50 else "", str(l)] + [f"{x:.1f}" for x in v] + [f"{v.mean():.1f}"]) + " \\\\")
O["cov"] = "\n".join(L)
pd_ = T["partsdom"]
pf = T["partsfdom"]
c3 = lambda c: f"{S(c['ch'])} [{S(c['lo'])}, {S(c['hi'])}]"
G = [
    ("Complete method", pd_["MONTY"], None),
    ("Silence ignored", pd_["silence ignored"], T["parts"]["silence"]),
    ("Without the six estimators", pd_["message only"], T["parts"]["filters"]),
    ("Constant weights", pd_["constant weights"], T["parts"]["learned weights"]),
    ("Equal weights", pd_["equal weights"], T["parts"]["equal weights"]),
    ("Without correction", pd_["weights only"], T["parts"]["correction"]),
    ("Single filter", pd_["balanced"], T["parts"]["balanced only"]),
]
GF = [
    ("Single filter", pf["filter"], None),
    ("Silence ignored", pf["filter, no silence"], T["partsfilter"]["silence"]),
    ("Without link between hours", pf["filter, no link"], T["partsfilter"]["link in time"]),
    ("Without limits", pf["filter, no limits"], T["partsfilter"]["limits"]),
    ("Without residual", pf["filter, no residual"], T["partsfilter"]["residual"]),
    ("Without transform", pf["filter, no transform"], T["partsfilter"]["transform"]),
    ("Without weekend profile", pf["filter, no weekend"], T["partsfilter"]["weekend"]),
]
FX = T["few"]
G += [
    (n, FX[k], FX[k]["ch"])
    for k, n in (
        ("keep0", "Balanced filter and correction only"),
        ("keep04", "Balanced filter and regression only"),
        ("keep0123", "Four filters only"),
    )
    if k in FX
]
O["timeold"], O["timenew"] = f"{FX['one gating network']['Load']:.3f}", f"{FX['time']['Load']:.3f}"
O["timegain"] = f"{(1 - FX['time']['Load'] / gs['Balanced filter']['Load']) * 100:.0f}"
O["few"] = {k: (v["All"], v["ch"]["ch"], v["gain"]["ch"]) for k, v in FX.items()}
O["abl"] = "\n".join(
    [
        " & ".join([a] + [f"{q[d]:.3f}" for d in D5] + [f"{al(q):.3f}", "" if c is None else c3(c)]) + " \\\\"
        for a, q, c in G
    ]
    + ["\\midrule"]
    + [
        " & ".join([a] + [f"{q[d]:.3f}" for d in D5] + [f"{al(q):.3f}", "" if c is None else c3(c)]) + " \\\\"
        for a, q, c in GF
    ]
)
O["nofil"] = f"{T['parts']['filters']['ch']:.0f}"
O["const"] = f"{T['parts']['learned weights']['ch']:.0f}"
US = sorted(
    (m for m in T["over"]["resting"] if m not in ("MONTY", "Balanced filter")), key=lambda m: T["over"]["resting"][m]
)
O["uses"] = "\n".join(
    " & ".join([nm(m), f"{T['over']['resting'][m]:.1f}"] + [f"{T['top5'][m][d]:.1f}" for d in D5]) + " \\\\"
    for m in ["MONTY", "Balanced filter"] + US
).replace(nm(US[0]) + " &", "\\midrule\n" + nm(US[0]) + " &", 1)
BM = {d: max(T["top5max"][m][d] for m in US) for d in D5}
assert all(BM[d] < max(T["top5"][m][d] for m in US) for d in D5)
O["uses"] += (
    "\n\\midrule\nBest, maximum rule & "
    + " & ".join([f"{min(T['over']['maximum'][m] for m in US):.1f}"] + [f"{BM[d]:.1f}" for d in D5])
    + " \\\\"
)
print(
    "best use",
    {d: (max(T["top5max"][m][d] for m in US), max(T["top5"][m][d] for m in US), T["top5"]["MONTY"][d]) for d in D5},
    O["uses"],
)
O["overg"] = f"{T['over']['resting']['GRIN']:.1f}"
assert US[0] == "GRIN"
gb = T["gibbs"]
O.update(
    gnone=f"{gb['none']:.2f}",
    galone=f"{gb['alone']:.2f}",
    gone=f"{gb['one']:.3f}",
    gep=f"{gb['ep']:.3f}",
    gmce=f"{gb['mce']:.3f}",
)
lg = T["long"]
O.update(
    {
        k: f"{lg[v]:.3f}"
        for k, v in dict(
            gs="GRIN short",
            gl="GRIN long",
            ss="SAITS short",
            sl="SAITS long",
            ns="not-MIWAE short",
            nl="not-MIWAE long",
            il="ImputeFormer long",
            tk="tk",
            mo="monty",
        ).items()
    }
)
O["is"] = f"{lg['ImputeFormer short']:.3f}"
O["nb"] = str(lg["better"])
O["nof"] = str(lg["of"])
t5, t5m = T["top5"], T["top5max"]
O["topfive_check"] = {
    d: [
        t5["MONTY"][d],
        max((v[d], m) for m, v in t5.items() if m not in ("MONTY", "Balanced filter") and v[d] == v[d]),
        max((v[d], m) for m, v in t5m.items() if m not in ("MONTY", "Balanced filter")),
    ]
    for d in D5
}
q2 = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{C}/quantized_[0-9].jsonl"))])
q2["l"] = np.log(q2["all"] / q2.ref)
q2["r"] = q2.mx / q2.ref
Q8 = {
    (m, b): (float(np.exp(q.groupby("domain").l.mean().mean())), float(q.groupby("domain").r.mean().mean()))
    for (m, b), q in q2.groupby(["m", "q8"])
}
O["quant"] = "\n".join(
    " & ".join(
        [n, f"{Q8[k, False][0]:.3f}", f"{Q8[k, True][0]:.3f}", f"{Q8[k, False][1] + 0.:.3f}", f"{Q8[k, True][1]:.3f}"]
    )
    + " \\\\"
    for k, n in (
        ("resting", "MONTY"),
        ("maximum and two", "MONTY with maximum"),
        ("robin", "Round robin, two readings"),
        ("components", "Two principal components"),
    )
)
O["q8peak"] = f"{(1 - Q8['resting', True][1] / Q8['components', True][1]) * 100:.0f}"
O["q8both"] = f"{(1 - Q8['maximum and two', True][0] / Q8['resting', True][0]) * 100:.0f}"
print("8 bits", Q8, O["q8peak"], O["q8both"], max(Q8[m, True][0] / Q8[m, False][0] - 1 for m, _ in Q8))
# comparison without interpolated values
ZM = json.load(open(C + "/measured_summary.json"))
L = []
for n, k, r, c in (
    ("MONTY", "MONTY", "resting", None),
    ("Single filter", "Single filter", "resting", "single"),
    ("Truncated Kalman", "Truncated Kalman", "resting", "rest"),
    ("Robust Kalman", "Robust Kalman", "resting", "robust"),
    ("Extra Trees", "Extra Trees", "resting", "trees"),
    ("Truncated Kalman", "Truncated Kalman, maximum", "maximum", "mx"),
):
    L.append(
        " & ".join(
            [n, r]
            + [f"{ZM['dom'][k][d]:.3f}" for d in D5]
            + [f"{ZM['err'][k]:.3f}"]
            + (
                [f"{S(ZM[c]['ch'])} [{S(ZM[c]['lo'])}, {S(ZM[c]['hi'])}]", str(ZM[c]["periods"]), str(ZM[c]["nets"])]
                if c
                else ["", "", ""]
            )
        )
        + " \\\\"
    )
O["measured"] = "\n".join(L)
# selection of the rule in the design networks
geo_d = lambda q, k: np.exp(np.log(q.rel).groupby([q[k], q.domain]).mean().unstack().mean(axis=1))
d1, d2 = geo_d(pd.read_csv(C + "/rules_design.csv"), "cfg"), geo_d(pd.read_csv(C + "/design_messages.csv"), "m")
O["rest"] = "\n".join(
    [
        ("MONTY (rest of 2~h)" if h == 2 else f"Rest of {h}~h") + f" & {d1[f'rest{h} | read # steady']:.3f} \\\\"
        for h in (1, 2, 3, 6, 12, 24)
    ]
    + ["\\midrule"]
    + [
        f"{n} & {d2[k]:.3f} \\\\"
        for n, k in (("MONTY with maximum", "maximum and two in turn"), ("Maximum and rest of 2~h", "maximum and rest"))
    ]
)
# start dates and sensors of the test periods
import datetime

MN = ("Jan.", "Feb.", "Mar.", "Apr.", "May", "June", "July", "Aug.", "Sept.", "Oct.", "Nov.", "Dec.")
BACK = SH
two = {"SC9261", "SC10012"}
L = []
seen = []


def when(t):
    t = pd.Timestamp(t)
    return f"{MN[t.month - 1]}~{t.day}, {t.year}" + (f", {t.hour:02d}:00" if t.hour else "")


def ident(e, s):
    return (
        "_".join(s.split("_")[: 3 if s.split("_")[0] in two else 1])
        if e["domain"] == "PM2.5"
        else s[:8] if e["net"].startswith("WOW") else s
    ).replace("_", "\\_")


for e in TS:
    if e["net"] not in seen:
        seen.append(e["net"])
for d in D5:
    H = (
        "\\textit{%s.} "
        % dict(zip(D5, ("PM2.5", "Urban air temperature", "Hospital rooms", "Road speed", "Electric power")))[d]
    )
    k0 = len(L)
    for n in [n for n in seen if info.domain[info.net == n].iloc[0] == d]:
        q = [e for e in TS if e["net"] == n]
        L.append(
            ("\\textbf{%s:} " % BACK.get(n, n))
            + " ".join(
                f"({k + 1})~{when(e['t0'])}: " + ", ".join(ident(e, s) for s in e["names"]) + "."
                for k, e in enumerate(q)
            )
        )
    L[k0] = H + L[k0]
O["sensors"] = "\n\n".join(L).replace("\x86", "$\\dagger$")
amb = [s for e in TS if e["domain"] == "PM2.5" for s in e["names"] if s.split("_")[0] in two]
print("sensors", sum(len(e["names"]) for e in TS), "ambiguous first parts", amb, len(O["sensors"]))

for k in [k for k, v in O.items() if isinstance(v, str) and ("\\\\" in v or k == "sensors")]:
    open(f"{RES}/tables/{k}.tex", "w").write(O.pop(k) + "\n")
json.dump(O, open(RES + "/tables/numbers.json", "w"), default=float, indent=1)
