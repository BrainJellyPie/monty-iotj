"""Hourly PM2.5 of low-cost sensors (Zenodo 24678450), cut into 18 km x 18 km city networks."""

from paths import CACHE
import zipfile, io, os, sys, pickle, numpy as np, pandas as pd

C = CACHE
DESIGN = {
    "Skopje": ("MKD", 41.99, 21.43),
    "Zurich": ("CHE", 47.38, 8.54),
    "Basel": ("CHE", 47.56, 7.60),
    "Vilnius": ("LTU", 54.69, 25.27),
    "Brussels": ("BEL", 50.85, 4.36),
    "Antwerp": ("BEL", 51.21, 4.41),
    "Ghent": ("BEL", 51.05, 3.73),
    "Leuven": ("BEL", 50.88, 4.70),
    "Paris": ("FRA", 48.86, 2.35),
    "Lyon": ("FRA", 45.76, 4.84),
}
TEST = {
    "Sofia": ("BGR", 42.70, 23.32),
    "Plovdiv": ("BGR", 42.14, 24.75),
    "Varna": ("BGR", 43.21, 27.91),
    "Vienna": ("AUT", 48.21, 16.37),
    "Graz": ("AUT", 47.07, 15.44),
    "Budapest": ("HUN", 47.50, 19.04),
    "Bucharest": ("ROU", 44.43, 26.10),
    "Sarajevo": ("BIH", 43.86, 18.41),
    "Tuzla": ("BIH", 44.54, 18.67),
    "Belgrade": ("SRB", 44.79, 20.45),
    "London": ("GBR", 51.51, -0.13),
    "Bristol": ("GBR", 51.45, -2.59),
    "Athens": ("GRC", 37.98, 23.73),
    "Thessaloniki": ("GRC", 40.64, 22.94),
    "Patras": ("GRC", 38.25, 21.74),
    "Milan": ("ITA", 45.46, 9.19),
    "Turin": ("ITA", 45.07, 7.69),
    "Warsaw": ("POL", 52.23, 21.01),
    "Krakow": ("POL", 50.06, 19.94),
    "Amsterdam": ("NLD", 52.37, 4.90),
    "Utrecht": ("NLD", 52.09, 5.12),
    "Eindhoven": ("NLD", 51.44, 5.48),
    "Prague": ("CZE", 50.08, 14.43),
    "Bratislava": ("SVK", 48.15, 17.11),
    "Stockholm": ("SWE", 59.33, 18.06),
    "Pristina": ("XKO", 42.66, 21.17),
    "Dublin": ("IRL", 53.35, -6.26),
    "Madrid": ("ESP", 40.42, -3.70),
}
info = pd.read_csv(C + "/pm/Sensor_Information.csv").drop_duplicates("sensor_name").set_index("sensor_name")
out = {}
for split, cities in (("design", DESIGN), ("test", TEST)):
    for city, (cc, la, lo) in cities.items():
        z = zipfile.ZipFile(f"{C}/pm/{cc}.zip")
        have = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith(".csv") and "_B_" not in n}
        d = info[info.index.isin(have)]
        x = (d.lon - lo) * 111.32 * np.cos(np.radians(la))
        y = (d.lat - la) * 110.57
        sel = d.index[(x.abs() < 9) & (y.abs() < 9)]
        S = {}
        for n in sel:
            a = pd.read_csv(io.BytesIO(z.read(have[n])), usecols=["hour_timestamp", "raw_pm2.5"])
            a["t"] = pd.to_datetime(a.hour_timestamp).dt.tz_localize(None)
            a = a[a.t >= "2019-01-01"].drop_duplicates("t").set_index("t")["raw_pm2.5"]
            if len(a) > 24 * 30:
                S[n] = a.clip(0, 300).astype("float32")
        if len(S) < 12:
            print(city, "only", len(S), flush=True)
            continue
        V = pd.DataFrame(S).sort_index()
        V = V.reindex(pd.date_range(V.index[0], V.index[-1], freq="h"))
        pos = {n: (float(x[n]), float(y[n])) for n in S}
        out[city] = (split, V, pos)
        print(
            split,
            city,
            V.shape,
            "median active",
            int(V.notna().sum(axis=1).median()),
            "max",
            int(V.notna().sum(axis=1).max()),
            flush=True,
        )
pickle.dump(out, open(C + "/pm_cities.pkl", "wb"))
