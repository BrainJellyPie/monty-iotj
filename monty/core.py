"""Gateway rules, commissioning step, and filter of MONTY.

reading    x_it = b_i(c) + s_i(h) * g^-1(z_it)      b: calendar profile, s: hourly scale, g: shared monotone warp
field      z_t  = u_t + o_t                          u: fast field (vector autoregression), o: slow offsets (random walk)
message    (j, m)                                    x_j = m, or only x_j's regular part <= m when a local event lifted it;  x_i <= m for i != j
A monotone warp keeps every inequality of the message, so the whole filter works on z.
"""

import numpy as np, numba as nb
from math import erfc, exp, log, sqrt, pi

S2, SP = sqrt(2.0), sqrt(2 * pi)


# ---------------------------------------------------------------- gateway
def report(X, mu, sd, rule="max", k=1, rng=None):
    """indices of the k sensors that the gateway names in each hour, most extreme first"""
    T, N = X.shape
    if rule == "max":
        return np.argsort(-X, 1, kind="stable")[:, :k]
    if rule == "min":
        return np.argsort(X, 1, kind="stable")[:, :k]
    if rule == "odd":
        return np.argsort(-np.abs((X - mu) / sd), 1, kind="stable")[:, :k]
    if rule == "random":
        return np.argsort((rng or np.random.default_rng(0)).random((T, N)), 1)[:, :k]
    if rule == "robin":
        return (np.arange(T)[:, None] * k + np.arange(k)[None]) % N
    raise ValueError(rule)


def bounds(X, R, ok, mu, sd, rule):
    """bounds of the sensors that a message does not name, in raw units"""
    T, N = X.shape
    hi = np.full((T, N), np.inf)
    lo = np.full((T, N), -np.inf)
    last = X[np.arange(T), R[:, -1]]
    if rule == "max":
        hi[:] = last[:, None]
    if rule == "min":
        lo[:] = last[:, None]
    if rule == "odd":
        d = np.abs((last - mu[R[:, -1]]) / sd[R[:, -1]])[:, None]
        hi = mu + d * sd
        lo = mu - d * sd
    hi[~ok] = np.inf
    lo[~ok] = -np.inf
    return lo, hi


def message(X, D, rule="max", k=1, ok=None, rng=None, hold=2):
    """content of the messages: named sensors R, and a lower and an upper limit for each sensor"""
    T, N = X.shape
    mu, sd = X[:D].mean(0), X[:D].std(0) + 1e-6
    ok = np.ones(T, bool) if ok is None else ok
    if rule != "rest":
        R = report(X, mu, sd, rule, k, rng)
        lo, hi = bounds(X, R, ok, mu, sd, rule)
        return R, lo, hi
    R = np.zeros((T, 1), int)
    lo = np.full((T, N), -np.inf)
    hi = np.full((T, N), np.inf)
    last = np.full(N, -(10**6))
    for t in range(T):  # resting rule: a named sensor rests for `hold` hours, and the highest of the others is named
        rest = t - last <= hold
        rest = rest if rest.sum() < N - 1 else np.zeros(N, bool)
        j = np.argmax(np.where(rest, -np.inf, X[t]))
        R[t, 0] = j
        hi[t] = np.where(rest, np.inf, X[t, j])
        last[j] = t
    lo[~ok] = -np.inf
    hi[~ok] = np.inf
    return R, lo, hi


# ---------------------------------------------------------------- commissioning
def warp(y, a):  # sinh-arcsinh family: a = (skew, tail)
    return y if a == (0.0, 1.0) else np.sinh(np.clip(a[1] * np.arcsinh(y) - a[0], -20, 20))


def unwarp(z, a):
    return z if a == (0.0, 1.0) else np.sinh(np.clip((np.arcsinh(z) + a[0]) / a[1], -20, 20))


def dwarp(y, a):
    return np.cosh(a[1] * np.arcsinh(y) - a[0]) * a[1] / np.sqrt(1 + y * y)


FLAT = ((0.0, 1.0),)
WARPS = tuple((e, d) for d in (1.0, 0.85, 0.7) for e in (0.0, -0.15, 0.15, -0.3, 0.3, -0.5, 0.5))


def calendar(T, dow, period=24):
    h = np.arange(T) % period
    d = (dow + np.arange(T) // period) % 7
    return h, (d >= 5).astype(int)


def profile(A, h, we, eb=True, weekend=True, period=24):
    """hour-of-day profile of every sensor, and of weekends, shrunk according to its accuracy in the commissioning days"""
    D, N = A.shape
    nd = D // period
    mu = A.mean(0)
    B = (A - mu)[: nd * period].reshape(nd, period, N)
    w = we[: nd * period : period]
    P = B.mean(0)
    E = B - P
    dm = E.mean(1)
    r = np.clip((dm[1:] * dm[:-1]).mean() / ((dm**2).mean() + 1e-12), 0, 0.8)
    ne = nd * (1 - r) / (1 + r)

    def shr(P, noise):
        noise = noise * float(eb)
        com = P.mean(1, keepdims=True)
        ind = P - com
        kc = max(0.0, 1 - noise.mean() / (com.var() + 1e-12)) if eb else 1.0
        ki = np.maximum(0.0, 1 - noise.mean(0) / (ind.var(0) + 1e-12)) if eb else 1.0
        return com * kc + ind * ki

    v = (E**2).mean(0)
    out = np.stack([shr(P, v / ne)] * 2)
    if weekend and w.sum() >= 2 and (1 - w).sum() >= 2:
        dw = B[w == 1].mean(0) - B[w == 0].mean(0)
        f = np.array([-w.mean(), 1 - w.mean()])
        Rr = E - np.where(w == 1, f[1], f[0])[:, None, None] * dw
        v = (Rr**2).mean(0)
        dw = shr(dw, v * (1 / w.sum() + 1 / (1 - w).sum()) * (nd / ne))
        out[0] += f[0] * dw
        out[1] += f[1] * dw
    return mu, out


def commission(
    A,
    dow=0,
    period=24,
    ridge=0.15,
    shrink=0.1,
    rho=0.98,
    drift=1.0,
    drift_common=0.5,
    eb=True,
    hetero=1.0,
    weekend=True,
    warps=FLAT,
    tie="zero",
    floor=0.15,
    nug=0.0,
    qinf=1.0,
    clean=0.0,
    pev=1.0,
):
    """profile, scale, transform, dynamics, and variances of the slow offsets from the days with all readings"""
    D, N = A.shape
    h, we = calendar(D, dow, period)
    mu, prof = profile(A, h, we, eb, weekend, period)
    E = A - mu - prof[we, h]
    sd = E.std(0) + 1e-6
    sd = np.maximum(sd, floor * np.median(sd))
    if hetero > 0:  # hourly scale, partially pooled across sensors
        V = np.stack([(E[h == q] ** 2).mean(0) for q in range(period)])
        V = (np.roll(V, 1, 0) + 2 * V + np.roll(V, -1, 0)) / 4
        rel = V / sd**2
        pool = rel.mean(1, keepdims=True)
        s = np.sqrt(np.maximum((0.5 * rel + 0.5 * pool) ** hetero, 0.02)) * sd
    else:
        s = np.repeat(sd[None], period, 0)
    Y = E / s[h]
    best = None
    for a in warps:  # one shape for all sensors, chosen by Gaussian likelihood
        W = warp(Y, a)
        ll = -np.log(W.std(0)).mean() + (np.log(dwarp(Y, a)).mean() if a != (0.0, 1.0) else 0.0)
        if best is None or ll > best[0] + 1e-9:
            best = (ll, a, W)
    a, Z = best[1], best[2]
    mz = Z.mean(0)
    Z = Z - mz
    I = np.eye(N)
    pon, est, psty = np.full(N, 1e-3), np.full(N, 1.5), 0.5
    if clean > 0:  # local events: part of a reading that the other sensors do not explain
        Cr = np.cov(Z.T)
        Kp = np.linalg.inv(0.9 * Cr + 0.1 * np.trace(Cr) / N * I)
        r = (Z @ Kp) / np.diag(Kp)
        r = r - np.median(r, 0)
        q = 1.4826 * np.median(np.abs(r), 0) + 0.05
        exs = np.maximum(r - 3 * q, 0)
        hit = r > clean * q
        n = hit.sum(0)
        pool = hit.mean()
        pon = np.clip((n + 24 * pool) / (D + 24), 1e-4, 0.3) * pev
        amp = np.where(hit, r, 0).sum(0)
        est = np.clip((amp + 24 * pool * (r[hit].mean() if hit.any() else 1.0)) / (n + 24 * pool + 1e-9), 0.3, 6.0)
        a_, b_ = hit[1:], hit[:-1]
        psty = float(np.clip((a_ & b_).sum() / max(b_.sum(), 1), 0.0, 0.95))
        Z = Z - np.where(hit, r, 0)
        Z = Z - 0.0
    G0, G1, G2 = Z[:-1].T @ Z[:-1] / D, Z[1:].T @ Z[:-1] / D, Z[2:].T @ Z[:-2] / D
    tr = np.trace(G0) / N
    c0, c1, c2 = np.diag(G0), np.maximum(np.diag(G1), 1e-3), np.maximum(np.diag(G2), 1e-3)
    rn = np.clip(c0 - np.minimum(c1**2 / c2, c0), 0, 0.8 * c0) * nug
    G0 = G0 - np.diag(rn)
    C = np.cov(Z.T)
    C = (1 - shrink) * C + shrink * np.diag(np.diag(C)) + 1e-5 * I
    if tie == "zero":
        Phi = G1 @ np.linalg.inv(G0 + ridge * tr * I)
    else:
        d = np.diag(np.clip(np.diag(G1) / (np.diag(G0) + 1e-9), 0, 0.995))
        Phi = d + (G1 - d @ G0) @ np.linalg.inv(G0 + ridge * tr * I)
    Phi = Phi * min(1.0, rho / np.abs(np.linalg.eigvals(Phi)).max())
    W = Z[1:] - Z[:-1] @ Phi.T
    Q = np.cov(W.T)
    if nug:
        Q = Q - np.diag(rn) - Phi @ np.diag(rn) @ Phi.T
        ew, eV = np.linalg.eigh((Q + Q.T) / 2)
        Q = (eV * np.maximum(ew, 1e-3)) @ eV.T
    Q = qinf * ((1 - shrink) * Q + shrink * np.diag(np.diag(Q)) + 1e-6 * I)
    nd = max(D // period, 2)
    dm = Z[: nd * period].reshape(nd, period, N).mean(1)
    dd = np.diff(dm, axis=0)
    vc = dd.mean(1).var() + 1e-6
    vi = (dd - dd.mean(1, keepdims=True)).var(0) + 1e-6
    vi = 0.5 * vi + 0.5 * np.median(vi)
    So = np.diag(rn + 1e-6) if nug else drift * 0.1 / period * (drift_common * vc * np.ones((N, N)) + np.diag(vi))
    po = np.zeros(N) if nug else np.ones(N)
    return dict(
        mu=mu,
        sd=sd,
        prof=prof,
        s=s,
        a=a,
        mz=mz,
        C=C,
        Phi=np.ascontiguousarray(Phi),
        Q=Q,
        So=So,
        po=po,
        z0=Z[-1].copy(),
        Z=Z,
        dow=dow,
        period=period,
        pon=pon,
        est=est,
        psty=psty,
    )


# ---------------------------------------------------------------- compiled update of the filter
@nb.njit(cache=True)
def _tn(m, s2, lo, hi):
    """mean and variance of N(m, s2) cut to [lo, hi]"""
    s = sqrt(s2)
    a = max((lo - m) / s, -1e3)
    b = min((hi - m) / s, 1e3)
    Fa = 0.0 if a < -37 else 0.5 * erfc(-a / S2)
    Fb = 1.0 if b > 37 else 0.5 * erfc(-b / S2)
    Z = Fb - Fa
    if Z < 1e-10:  # far tail: asymptotics on the nearer bound
        if b < 0:
            return hi - s / (abs(b) + 1.0), max(s2 / (1 + b * b), 1e-9 * s2)
        return lo + s / (abs(a) + 1.0), max(s2 / (1 + a * a), 1e-9 * s2)
    pa = 0.0 if a < -37 else exp(-a * a / 2) / SP
    pb = 0.0 if b > 37 else exp(-b * b / 2) / SP
    d = (pa - pb) / Z
    q = ((a * pa if a > -37 else 0.0) - (b * pb if b < 37 else 0.0)) / Z
    return m + s * d, max(s2 * (1 + q - d * d), 1e-6 * s2)


@nb.njit(cache=True)
def _emg(y, m, s2, sc):
    """log density of N(m, s2) + Exponential(mean sc) at y"""
    s = sqrt(s2)
    l = 1 / sc
    a = l / 2 * (2 * m + l * s2 - 2 * y)
    z = (m + l * s2 - y) / (S2 * s)
    if z > 5.5:
        return log(l / 2) + a - z * z - log(z * sqrt(pi))
    return log(l / 2) + a + log(max(erfc(z), 1e-300))


@nb.njit(cache=True)
def _rank1(m, P, c, dp, dv, mi, v):
    """add precision dp and shift dv to the reading whose covariance with the state is c"""
    g = 1 / (1 + dp * v)
    u = (dv - dp * mi) * g
    w = dp * g
    S = len(m)
    for a in range(S):
        m[a] += c[a] * u
        f = c[a] * w
        for b in range(S):
            P[a, b] -= f * c[b]


@nb.njit(cache=True)
def _col(P, i, N, slow):
    S = P.shape[0]
    c = np.empty(S)
    if slow:
        for a in range(S):
            c[a] = P[a, i] + P[a, N + i]
    else:
        for a in range(S):
            c[a] = P[a, i]
    return c


@nb.njit(cache=True)
def _ep(m, P, N, slow, lo, hi, skip, sweeps):
    """expectation propagation for the N - k inequalities of one message"""
    tp = np.zeros(N)
    tv = np.zeros(N)
    for sw in range(sweeps):
        ch = 0.0
        for j in range(N):
            if skip[j]:
                continue
            c = _col(P, j, N, slow)
            v = c[j] + (c[N + j] if slow else 0.0)
            mi = m[j] + (m[N + j] if slow else 0.0)
            pc = 1 / v - tp[j]
            if pc <= 1e-9:
                continue
            vc = 1 / pc
            mc = vc * (mi / v - tv[j])
            sc = sqrt(vc)
            if (hi[j] - mc) > 6 * sc and (mc - lo[j]) > 6 * sc:
                if tp[j] == 0.0:
                    continue
                nq = 0.0
                nv = 0.0
            else:
                mh, vh = _tn(mc, vc, lo[j], hi[j])
                nq = max(1 / vh - pc, 0.0)
                nv = mh / vh - mc * pc
            dp = nq - tp[j]
            dv = nv - tv[j]
            if abs(dp) * v < 1e-7 and abs(dv) * sqrt(v) < 1e-7:
                continue
            _rank1(m, P, c, dp, dv, mi, v)
            tp[j] = nq
            tv[j] = nv
            ch = max(ch, abs(dp) * v)
        if ch < 1e-3:
            break


@nb.njit(cache=True)
def _filter(
    Y,
    LO,
    HI,
    R,
    ok,
    z0,
    Phi,
    Q,
    So,
    po,
    C,
    D,
    slow,
    trunc,
    temporal,
    switch,
    pon,
    est,
    psty,
    p_stay,
    huber,
    memo,
    tau,
    sweeps,
    keep,
):
    T, N = Y.shape
    rp = np.ones(N)
    k = R.shape[1]
    S = 2 * N if slow else N
    L = T - D
    out = np.zeros((L, N))
    var = np.zeros((L, N))
    prior = np.zeros((L, N))
    pvar = np.zeros((L, N))
    wev = np.zeros((L, N))
    sur = np.zeros(L)
    KL = L if keep else 1
    MF = np.zeros((KL, S))
    PF = np.zeros((KL, S, S))
    MP = np.zeros((KL, S))
    PP = np.zeros((KL, S, S))
    m = np.zeros(S)
    m[:N] = z0
    P = np.zeros((S, S))
    P[:N, :N] = Q * 0.5
    PhiT = np.ascontiguousarray(Phi.T)
    if slow:
        P[N:, N:] = np.diag(np.diag(So) / np.maximum(1 - po**2, 0.04))
    ev = pon / (pon + 1 - psty)
    exc = np.zeros(N)
    for t in range(D, T):
        mp = np.zeros(S)
        Pp = np.zeros((S, S))
        Pu = np.ascontiguousarray(P[:N, :N])
        if temporal:
            mp[:N] = Phi @ m[:N].copy()
            Pp[:N, :N] = Phi @ Pu @ PhiT + Q
        else:
            Pp[:N, :N] = C
        if slow:
            mp[N:] = po * m[N:]
            Pp[N:, N:] = P[N:, N:] * np.outer(po, po) + So
            if temporal:
                G = (Phi @ np.ascontiguousarray(P[:N, N:])) * po
                Pp[:N, N:] = G
                Pp[N:, :N] = G.T
        m = mp.copy()
        P = Pp.copy()
        l = t - D
        for i in range(N):
            prior[l, i] = m[i] + (m[N + i] if slow else 0.0)
            pvar[l, i] = P[i, i] + (P[N + i, N + i] + 2 * P[i, N + i] if slow else 0.0)
        skip = np.zeros(N, nb.boolean)
        ev = psty * ev + pon * (1 - ev)
        exc = exc * p_stay
        if ok[t]:
            for q in range(k):
                j = R[t, q]
                y = Y[t, j]
                c = _col(P, j, N, slow)
                v = c[j] + (c[N + j] if slow else 0.0)
                mi = m[j] + (m[N + j] if slow else 0.0)
                z = (y - mi) / sqrt(v)
                w = 1.0
                if q == 0:
                    sur[l] = z
                if switch:  # probability that a local event raised the reading of the named sensor
                    l0 = -0.5 * z * z - 0.5 * log(v) - log(SP)
                    l1 = _emg(y, mi, v, est[j])
                    w = 1 / (
                        1 + exp(min(max(log(max(ev[j], 1e-6)) + l1 - log(max(1 - ev[j], 1e-6)) - l0, -50.0), 50.0))
                    )
                    mt, vt = _tn(mi, v, -1e18, y)
                    mh = w * y + (1 - w) * mt
                    vh = w * 1e-4 * v + (1 - w) * vt + w * (1 - w) * (y - mt) ** 2
                    ev[j] = 1 - w
                else:
                    mh = y
                    vh = 1e-4 * v
                if (
                    huber > 0 and abs(z) > huber and (not switch or z < 0)
                ):  # limit for the remaining error of the prediction
                    r2 = v * (abs(z) / huber - 0.999)
                    dp = 1 / r2
                    dv = y / r2
                else:
                    dp = 1 / vh - 1 / v
                    dv = mh / vh - mi / v
                if tau > 0:  # reliability: a sensor with repeated large errors of its prediction gets a smaller weight
                    rp[j] = memo * rp[j] + (1 - memo) * min(z * z, 100.0)
                    g = max(1.0, rp[j] / tau) ** 2
                    if g > 1:
                        r2 = 1 / dp if dp > 0 else 1e9
                        f2 = 1 / (1 + (g - 1) * (r2 + v) / r2) if r2 > 1e-9 else 0.0
                        r3 = max(r2, 1e-4 * v) + (g - 1) * (r2 + v)
                        mu_ = dv / dp if dp > 0 else 0.0
                        dp = 1 / r3
                        dv = mu_ / r3
                if dp > 1e-9 / v:
                    _rank1(m, P, c, dp, dv, mi, v)
                skip[j] = True
            if trunc:
                _ep(m, P, N, slow, LO[t], HI[t], skip, sweeps)
            if (
                True
            ):  # part of the reading that the common dynamics do not explain; it remains with the sensor and decays
                for q in range(k):
                    j = R[t, q]
                    exc[j] = Y[t, j] - m[j] - (m[N + j] if slow else 0.0)
        wev[l] = exc
        for i in range(N):
            if skip[i]:
                out[l, i] = Y[t, i]
                var[l, i] = 0.0
            else:
                out[l, i] = min(m[i] + (m[N + i] if slow else 0.0) + exc[i], HI[t, i])
                out[l, i] = max(out[l, i], LO[t, i])
                var[l, i] = max(P[i, i] + (P[N + i, N + i] + 2 * P[i, N + i] if slow else 0.0), 1e-8)
        P = (P + P.T) / 2
        for a in range(S):
            P[a, a] = max(P[a, a], 1e-9)
        if keep:
            MF[l] = m
            PF[l] = P
            MP[l] = mp
            PP[l] = Pp
    return out, var, prior, pvar, wev, sur, MF, PF, MP, PP


COMM = dict()
FILT = dict(
    slow=False, trunc=True, temporal=True, switch=False, p_stay=0.8, huber=0.0, memo=0.9, tau=0.0, sweeps=3, keep=False
)
GH = np.polynomial.hermite_e.hermegauss(9)


class Belief:
    """posterior of every reading at every operating step"""

    def __init__(s, p, D, T, R, lo, hi, X):
        s.p, s.D = p, D
        h, we = calendar(T, p["dow"], p["period"])
        s.b = (p["mu"] + p["prof"][we, h])[D:]
        s.sc = p["s"][h][D:]
        s.R = R[D:]
        s.lo, s.hi = lo[D:], hi[D:]
        s.M = np.zeros((T - D, X.shape[1]), bool)
        for q in range(R.shape[1]):
            s.M[np.arange(T - D), s.R[:, q]] = True
        s.xr = X[D:]
        s.ok = np.ones(T - D, bool)

    def raw(s, z):
        return s.b + s.sc * unwarp(z + s.p["mz"], s.p["a"])

    def fix(s, x):
        return np.where(s.M & s.ok[:, None], s.xr, np.clip(x, s.lo, s.hi))

    def mean(s, m=None, v=None):
        m = s.m if m is None else m
        v = s.v if v is None else v
        if s.p["a"] == (0.0, 1.0):
            return s.fix(s.raw(m))
        sd = np.sqrt(v)
        return s.fix(sum(w * np.clip(s.raw(m + q * sd), s.lo, s.hi) for q, w in zip(*GH)) / GH[1].sum())

    def quantile(s, z, g=1.0, m=None, v=None):
        m = s.m if m is None else m
        v = s.v if v is None else v
        return s.fix(s.raw(m + z * g * np.sqrt(v)))


def monty(X, D, rule="max", k=1, R=None, ok=None, dow=0, params=None, comm={}, smooth_=False, msg=None, **kw):
    """all readings of X[:D] are used, afterwards only those named in R"""
    T, N = X.shape
    p = params or commission(X[:D], dow, **{**COMM, **comm})
    f = {**FILT, **kw}
    ok = np.ones(T, bool) if ok is None else ok
    R, lo, hi = msg or (
        message(X, D, rule, k, ok) if R is None else (R, *bounds(X, R, ok, X[:D].mean(0), X[:D].std(0) + 1e-6, rule))
    )
    h, we = calendar(T, dow, p["period"])
    b = p["mu"] + p["prof"][we, h]
    s = p["s"][h]
    g = lambda x: warp((x - b) / s, p["a"]) - p["mz"]
    Y = g(X)
    LO = np.where(np.isfinite(lo), g(np.where(np.isfinite(lo), lo, 0)), -1e18)
    HI = np.where(np.isfinite(hi), g(np.where(np.isfinite(hi), hi, 0)), 1e18)
    if smooth_:
        f["keep"] = True
    a = _filter(
        np.ascontiguousarray(Y),
        LO,
        HI,
        R.astype(np.int64),
        ok,
        p["z0"],
        p["Phi"],
        p["Q"],
        p["So"],
        p["po"],
        p["C"],
        D,
        f["slow"],
        f["trunc"],
        f["temporal"],
        f["switch"],
        p["pon"],
        p["est"],
        p["psty"],
        f["p_stay"],
        f["huber"],
        f["memo"],
        f["tau"],
        f["sweeps"],
        f["keep"],
    )
    B = Belief(p, D, T, R, lo, hi, X)
    B.m, B.v, B.pm, B.pv, B.ev, B.sur, B.MF, B.PF, B.MP, B.PP = a
    B.ok = ok[D:]
    B.HI, B.LO = HI[D:], LO[D:]
    if smooth_:
        B.sm, B.sv = smooth(B, p, N, f["slow"])
    return B


def smooth(B, p, N, slow):
    """Rauch-Tung-Striebel smoother over the moment-matched distributions"""
    MF, PF, MP, PP = B.MF, B.PF, B.MP, B.PP
    L, S = MF.shape
    F = np.eye(S)
    F[:N, :N] = p["Phi"]
    ms, Ps = MF[-1].copy(), PF[-1].copy()
    H = np.hstack([np.eye(N)] * 2) if slow else np.eye(N)
    out = np.zeros((L, N))
    var = np.zeros((L, N))
    out[-1] = H @ ms
    var[-1] = np.einsum("ij,jk,ik->i", H, Ps, H)
    for t in range(L - 2, -1, -1):
        G = np.linalg.solve(PP[t + 1] + 1e-9 * np.eye(S), F @ PF[t]).T
        ms = MF[t] + G @ (ms - MP[t + 1])
        Ps = PF[t] + G @ (Ps - PP[t + 1]) @ G.T
        out[t] = H @ ms
        var[t] = np.einsum("ij,jk,ik->i", H, Ps, H)
    return np.where(B.M, B.m, out), np.where(B.M, 0, np.maximum(var, 1e-9))
