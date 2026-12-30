"""Hourly air temperature of citizen weather stations (WOW-BE raw data, Zenodo 24711881), May to July 2026, six dense regions."""

from paths import CACHE
import os, sys, pickle, numpy as np, pandas as pd

C = CACHE
acc = []
loc = []
for m in ("2026_05", "2026_06", "2026_07"):
    n = 0
    for d in pd.read_csv(
        f"{C}/wow_{m}.csv.gz",
        usecols=["site_id", "dateutc", "tempf", "longitude", "latitude"],
        chunksize=2_000_000,
        dtype={"site_id": "category", "tempf": "float32", "longitude": "float32", "latitude": "float32"},
        low_memory=True,
    ):
        d = d[(d.tempf > -20) & (d.tempf < 125) & d.latitude.between(49, 54) & d.longitude.between(-2, 8)]
        d["site_id"] = d.site_id.astype(str)
        loc.append(d.groupby("site_id")[["longitude", "latitude"]].median())
        d["h"] = pd.to_datetime(d.dateutc.str.slice(0, 13), format="%Y-%m-%d %H", errors="coerce")
        acc.append(d.groupby(["site_id", "h"]).tempf.agg(["sum", "count"]))
        n += len(d)
    acc = [pd.concat(acc).groupby(level=[0, 1]).sum()]
    print(m, n, len(acc[0]), flush=True)
A = acc[0]
V = ((A["sum"] / A["count"] - 32) / 1.8).unstack(0).astype("float32").sort_index()
V = V[(V.index >= "2026-05-01") & (V.index < "2026-08-01")]
L = pd.concat(loc).groupby(level=0).median()
V.to_pickle(C + "/wow_all.pkl")
L.to_pickle(C + "/wow_loc.pkl")
V = V.loc[:, V.notna().mean() > 0.94]
L = L.loc[V.columns]
print("stations", V.shape, flush=True)
out = {}
used = np.zeros(len(L), bool)
for r in range(6):  # densest 90 km x 90 km boxes, one after another
    x = L.longitude.values * 111.32 * np.cos(np.radians(51.5))
    y = L.latitude.values * 110.57
    best = None
    for i in np.where(~used)[0]:
        q = (np.abs(x - x[i]) < 45) & (np.abs(y - y[i]) < 45) & ~used
        if best is None or q.sum() > best[0]:
            best = (q.sum(), q, i)
    q = best[1]
    used |= q
    B = V.iloc[:, np.where(q)[0]]
    med = B.median(axis=1)
    D = B.sub(med, axis=0)
    ok = (B.corrwith(med) > 0.8) & (D.abs().mean() < 5) & (B.diff().abs().max() < 20) & ((B.diff() == 0).mean() < 0.3)
    B = B.loc[:, ok]
    name = f"R{r + 1} ({L.latitude.values[best[2]]:.1f}N {L.longitude.values[best[2]]:.1f}E)"
    out[name] = (B, pd.DataFrame(dict(x=x[q][ok.values], y=y[q][ok.values]), index=B.columns))
    print(name, int(q.sum()), "kept", B.shape[1], flush=True)
pickle.dump(out, open(C + "/wow.pkl", "wb"))
