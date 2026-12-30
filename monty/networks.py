"""Periods: one gateway, N sensors, 14 commissioning days with all readings, then 60 operating days with one message per hour."""

from paths import CACHE
import os, io, zipfile, pickle, numpy as np, pandas as pd

C = CACHE


def near(df, i, n):
    d = np.hypot((df.x - df.x.iloc[i]).values, (df.y - df.y.iloc[i]).values)
    return np.argsort(d)[:n]


def traffic(which):
    V = pd.read_csv(f"{C}/{which}.csv", index_col=0, parse_dates=True)
    V.columns = V.columns.astype(str)
    L = (
        pd.read_csv(C + "/metr_loc.csv").rename(columns=dict(latitude="lat", longitude="lon"))
        if which == "METR-LA"
        else pd.read_csv(C + "/bay_loc.csv", header=None, names=["sensor_id", "lat", "lon"])
    )
    L["sensor_id"] = L.sensor_id.astype(str)
    L = L.set_index("sensor_id").loc[V.columns]
    V = V.where(V > 0).resample("h").mean()  # zeros are silent detectors
    pos = pd.DataFrame(
        dict(x=(L.lon - L.lon.mean()) * 111.32 * np.cos(np.radians(L.lat.mean())), y=(L.lat - L.lat.mean()) * 110.57)
    )
    return -V, pos  # the sign of the speed is reversed: the highest reading is that of the slowest detector


def electricity():
    p = C + "/elec.pkl"
    if os.path.exists(p):
        return pd.read_pickle(p)
    z = zipfile.ZipFile(C + "/uci321.zip")
    n = [x for x in z.namelist() if x.endswith(".txt") and "MACOS" not in x][0]
    V = (
        pd.read_csv(z.open(n), sep=";", decimal=",", index_col=0, parse_dates=True)
        .astype("float32")
        .resample("h")
        .mean()
    )
    V.to_pickle(p)
    return V


def hospital():
    V = pd.read_csv(C + "/hosp_Ti.csv", encoding="latin1", index_col=0, na_values=["NA"], parse_dates=True)
    return V


def freiburg():
    p = C + "/freiburg.pkl"
    if os.path.exists(p):
        return pd.read_pickle(p)
    d = pd.read_csv(C + "/freiburg.csv", header=None, skiprows=1, names=["t", "st", "var", "v", "kind"])
    d = d[d["var"] == "Ta_deg_C"]
    V = d.pivot(index="t", columns="st", values="v")
    V.index = pd.to_datetime(V.index).tz_localize(None)
    V = V.resample("h").mean().astype("float32")
    V.to_pickle(p)
    return V


def measured_series():
    """hourly series of the test networks before missing hours are interpolated, by the name of the network"""
    pm = pickle.load(open(C + "/pm_cities.pkl", "rb"))
    s = {c: V for c, (sp, V, _) in pm.items() if sp == "test"}
    s["PEMS-BAY"] = traffic("PEMS-BAY")[0]
    s["Clients B"] = electricity()
    z = zipfile.ZipFile(C + "/novisad.zip")
    V = pd.read_csv(z.open([i for i in z.namelist() if i.endswith(".csv")][0]))
    V.index = pd.to_datetime(V.date + " " + V.time, format="%d.%m.%Y %H:%M")
    s["Novi Sad"] = V.drop(columns=["date", "time"]).apply(pd.to_numeric, errors="coerce")
    H = hospital()
    s["UMC Freiburg"] = H[~H.index.duplicated()].resample("h").mean()
    for n, (V, _) in pickle.load(open(C + "/wow.pkl", "rb")).items():
        s["WOW " + n] = V
    return s


def cut(V, t0, T, cols, miss=0.05):
    B = V.iloc[t0 : t0 + T, cols]
    ok = B.notna().mean().values > 1 - miss
    B = B.iloc[:, ok]
    return B.interpolate(limit_direction="both"), np.asarray(cols)[ok]


def dedupe(X):
    """drop sensors that repeat another sensor's record"""
    keep = []
    for i in range(X.shape[1]):
        if all(np.mean(np.abs(X[:, i] - X[:, j]) < 1e-6) < 0.5 for j in keep):
            keep.append(i)
    return keep


def make(
    domain,
    net,
    split,
    V,
    pos,
    n_epi,
    seed,
    days=60,
    D=14,
    nmin=12,
    nmax=40,
    contiguous=False,
    tf=None,
    sdmin=0.0,
    tries=400,
    start=None,
    end=None,
):
    rng = np.random.default_rng(seed)
    out = []
    T = (D + days) * 24
    lo = 0 if start is None else V.index.searchsorted(pd.Timestamp(start))
    hi = (len(V) if end is None else V.index.searchsorted(pd.Timestamp(end))) - T
    if hi <= lo:
        return out
    used = []
    for _ in range(tries):
        if len(out) == n_epi:
            break
        t0 = lo + int(rng.integers(0, (hi - lo) // 24 + 1)) * 24
        t0 = min(t0, len(V) - T)
        if any(abs(t0 - u) < 24 * 20 for u in used) and _ < tries // 2:
            continue
        n = int(rng.integers(nmin, nmax + 1))
        av = np.where(V.iloc[t0 : t0 + T].notna().mean().values > 0.95)[0]
        if len(av) < nmin:
            continue
        if contiguous:
            q = near(pos.iloc[av], int(rng.integers(len(av))), n)
            cols = av[q]
        else:
            cols = rng.permutation(av)[:n]
        B, cols = cut(V, t0, T, cols)
        X = B.values.astype(float)
        X = tf(X) if tf else X
        ok = np.where((X[: D * 24].std(0) > sdmin) & np.isfinite(X).all(0))[0]
        X = X[:, ok]
        cols = cols[ok]
        kp = dedupe(X)
        X = X[:, kp]
        cols = cols[kp]
        if X.shape[1] < nmin:
            continue
        used.append(t0)
        out.append(
            dict(
                domain=domain,
                net=net,
                split=split,
                X=X,
                D=D * 24,
                t0=str(V.index[t0]),
                names=[str(V.columns[c]) for c in cols],
                pos=None if pos is None else pos.iloc[cols][["x", "y"]].values,
            )
        )
    return out


def load_factor(D):
    def f(X):
        cap = np.quantile(X[: D * 24], 0.995, axis=0)
        return X / np.maximum(cap, 1e-9)

    return f
