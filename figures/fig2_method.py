"""Fig. 2: overview of the method: python fig2_method.py"""

from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, PathPatch, Arc
from matplotlib.path import Path

H = 2.70
fig = canvas(H)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
rng = np.random.default_rng(4)
S7, S8, S9 = 7.3, 8.0, 8.8
BR = "#715A2E"


def box(x, y, w, h, c, title, num, a=0.055):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.06", fc=tint(c, a), ec=c, lw=0.9, zorder=2)
    )
    ax.add_patch(Circle((x + 0.115, y + h - 0.115), 0.073, fc="white", ec=c, lw=0.9, zorder=4))
    ax.text(
        x + 0.115, y + h - 0.12, num, ha="center", va="center", fontsize=S7, fontweight="bold", color=tc(c), zorder=5
    )
    ax.text(
        x + 0.22, y + h - 0.12, title, ha="left", va="center", fontsize=S9, fontweight="bold", color=tc(c), zorder=5
    )


def tx(x, y, s, c=INK, fs=S7, ha="center", w="normal", z=9, **k):
    return ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=tc(c), fontweight=w, zorder=z, **k)


def flow(p, c, lw=1.2, r=0.05, head=True, z=8):
    p = [np.array(q, float) for q in p]
    v = [p[0]]
    k = [Path.MOVETO]
    for a, b, e in zip(p[:-2], p[1:-1], p[2:]):
        u1 = (a - b) / np.linalg.norm(a - b)
        u2 = (e - b) / np.linalg.norm(e - b)
        rr = min(r, np.linalg.norm(a - b) / 2, np.linalg.norm(e - b) / 2)
        v += [b + u1 * rr, b, b + u2 * rr]
        k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    v.append(p[-1])
    k.append(Path.LINETO)
    ax.add_patch(
        FancyArrowPatch(
            path=Path(v, k),
            arrowstyle="-|>,head_width=2,head_length=3.6" if head else "-",
            mutation_scale=1,
            lw=lw,
            color=c,
            zorder=z,
            shrinkA=0,
            shrinkB=0,
            joinstyle="round",
            capstyle="butt",
        )
    )


def small(p, q, c, z=8):
    ax.annotate(
        "",
        p,
        q,
        arrowprops=dict(
            arrowstyle="-|>,head_width=1.5,head_length=2.4", color=c, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=1
        ),
        zorder=z,
    )


def bell(x, y, w, h, c, mu=0, sd=1, cut=None, span=3, z=6):
    t = np.linspace(-span, span, 120)
    f = np.exp(-0.5 * ((t - mu) / sd) ** 2)
    X = x + (t + span) / (2 * span) * w
    m = t <= (span if cut is None else cut)
    ax.fill_between(X[m], y, y + f[m] * h, color=c, alpha=0.28, lw=0, zorder=z)
    ax.plot(X[m], y + f[m] * h, color=c, lw=1.0, zorder=z + 1)
    if cut is not None:
        ax.plot(X[~m], y + f[~m] * h, color=c, lw=0.7, ls=(0, (2, 1.5)), zorder=z + 1)
        cx = x + (cut + span) / (2 * span) * w
        ax.plot([cx, cx], [y - 0.01, y + h * 1.12], color=BRICK, lw=1.1, zorder=z + 2)


def fan(p, q, c, lw=0.7, al=0.6):
    m = (p[0] + q[0]) / 2
    ax.add_patch(
        PathPatch(
            Path([p, (m, p[1]), (m, q[1]), q], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
            fc="none",
            ec=c,
            lw=lw,
            alpha=al,
            zorder=7,
        )
    )


def port(x, y, c, r=0.022, fc="white"):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=c, lw=0.9, zorder=9))


t = np.linspace(0, 1, 60)
T0 = H - 0.035  # upper edge of the top row

# 1 gateway --------------------------------------------------------------------------------------------------
gx, gw, gh = 0.03, 1.35, 1.22
gy = T0 - gh
box(gx, gy, gw, gh, BRICK, "Gateway", "1")
dw, dh = 0.185, 0.235
ys = [gy + 0.64, gy + 0.355]
tx(gx + gw / 2, gy + 0.965, "reports the highest")
for r in range(2):
    for c in range(5):
        i = r * 5 + c
        x = gx + 0.095 + c * 0.24
        y = ys[r]
        if i == 6:
            ax.add_patch(Rectangle((x, y), dw, dh, fc=tint(BRICK, 0.18), ec=BRICK, lw=1.2, zorder=4))
            ax.add_patch(
                Polygon(
                    [(x, y), (x - 0.072, y - 0.04), (x - 0.072, y + dh + 0.028), (x, y + dh)],
                    closed=True,
                    fc="white",
                    ec=BRICK,
                    lw=0.9,
                    zorder=6,
                )
            )
            tx(x + dw / 2, y + dh / 2, r"$m$", BRICK, S9)
        else:
            rest = i in (2, 8)
            ax.add_patch(
                Rectangle(
                    (x, y),
                    dw,
                    dh,
                    fc=tint(TAN, 0.14) if rest else "white",
                    ec=TAN if rest else SLATE,
                    lw=0.9,
                    zorder=4,
                    hatch="////" if rest else None,
                )
            )
            ax.add_patch(Circle((x + dw - 0.032, y + dh / 2), 0.012, fc=TAN if rest else SLATE, ec="none", zorder=6))
            tx(
                x + dw / 2 - 0.02,
                y + dh / 2,
                "z" if rest else "?",
                TAN if rest else SLATE,
                S8,
                w="bold",
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.92) if rest else None,
            )
ax.add_patch(
    FancyBboxPatch(
        (gx + 0.095, gy + 0.065),
        0.50,
        0.185,
        boxstyle="round,pad=0,rounding_size=.03",
        fc="white",
        ec=BRICK,
        lw=0.9,
        zorder=5,
    )
)
tx(gx + 0.345, gy + 0.157, r"$(j,\ m)$", BRICK, S9)
tx(gx + 0.985, gy + 0.215, "one message")
tx(gx + 0.985, gy + 0.105, "per hour")
xm = gx + 0.095 + 0.24 + dw / 2
flow([(xm, ys[1] - 0.012), (xm, gy + 0.255)], BRICK, 1.0)
for q in (0.045, 0.08, 0.115):
    ax.add_patch(Arc((gx + gw + 0.015, gy + 0.86), q * 2, q * 2, theta1=-50, theta2=50, color=BRICK, lw=0.9, zorder=8))

# 2 receiver ---------------------------------------------------------------------------------------------------
rx, rw, rh = 1.56, 1.33, gh
ry = gy
box(rx, ry, rw, rh, NAVY, "One message", "2")
b0 = ry + 0.29
tp = b0 + 0.53
ax.plot([rx + 0.08, rx + rw - 0.08], [tp, tp], color=BRICK, lw=1.2, zorder=7)
for i, h in enumerate([0.62, 0.5, 0.7, None, 0.55, 0.45, 0.64, None, 0.52]):
    x = rx + 0.09 + i * 0.13
    w_ = 0.092
    if i == 4:
        ax.add_patch(Rectangle((x, b0), w_, tp - b0, fc=tint(BRICK, 0.38), ec=BRICK, lw=0.8, zorder=5))
        continue
    if h is None:
        ax.add_patch(
            Rectangle((x, b0), w_, tp - b0 + 0.11, fc=tint(TAN, 0.16), ec=TAN, lw=0.8, ls=(0, (2, 1.2)), zorder=5)
        )
        continue
    Y = np.linspace(b0, tp, 19)
    for q in range(18):
        ax.add_patch(
            Rectangle(
                (x, Y[q]),
                w_,
                Y[1] - Y[0],
                fc=tint(NAVY, 0.06 + 0.38 * np.exp(-(((q / 18 - h) / 0.22) ** 2))),
                ec="none",
                zorder=5,
            )
        )
    ax.add_patch(Rectangle((x, b0), w_, tp - b0, fc="none", ec=NAVY, lw=0.6, zorder=6))
    small((x + w_ / 2, tp - 0.14), (x + w_ / 2, tp - 0.005), NAVY)
tx(
    rx + rw - 0.09,
    tp + 0.085,
    r"upper bound $m$",
    BRICK,
    ha="right",
    bbox=dict(fc=tint(NAVY, 0.055), ec="none", pad=0.6),
)
tx(rx + 0.10, ry + 0.195, r"$x_j=m$", BRICK, S8, ha="left")
tx(rx + 0.55, ry + 0.195, r"$x_i\leq m$", NAVY, S8, ha="left")
tx(rx + 0.10, ry + 0.075, "resting sensor: no bound", TAN, ha="left")

# 3 commissioning --------------------------------------------------------------------------------------------
cx, cy, cw, ch = 0.03, 0.075, 1.60, 1.20
box(cx, cy, cw, ch, OCHRE, "Commissioning", "3")
f = np.cumsum(rng.normal(size=40)) * 0.35 + 1.1 * np.sin(np.arange(40) / 24 * 2 * np.pi)
Z = f + np.linspace(-1, 1, 9)[:, None] + rng.normal(size=(9, 40)) * 0.35
pale = LinearSegmentedColormap.from_list("pale", ["#FBF6E9", "#F1DDB0", "#E1B06A", "#C97644"])
palb = LinearSegmentedColormap.from_list("palb", ["#FBF8F0", "#D3E0E5", "#93B3C2", "#4E7F9A"])


def pic(M, x, y, w, h, cm, ec):
    ax.imshow(M, extent=(x, x + w, y, y + h), aspect="auto", cmap=cm, zorder=5, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=0.6, zorder=6))


pic(Z, cx + 0.09, cy + 0.575, 0.70, 0.37, pale, OCHRE)
tx(cx + 0.44, cy + 0.495, "all readings")
x0 = cx + 0.95
for q, l in ((0, 1.3), (-1, 0.6), (1, 0.6)):
    ax.plot(
        x0 + t * 0.56,
        cy + 0.845 + q * 0.038 * (1 + 0.5 * np.sin(2 * np.pi * t)) + 0.065 * np.sin(2 * np.pi * (t - 0.25)),
        color=OCHRE,
        lw=l,
        zorder=6,
    )
tx(x0 + 0.28, cy + 0.665, "profile, scale")
ax.plot(x0 + 0.06 + t * 0.44, cy + 0.50 + 0.09 * (np.sinh((t - 0.5) * 4) / 3.7), color=PLUM, lw=1.3, zorder=6)
ax.plot(x0 + 0.06 + t * 0.44, cy + 0.50 + 0.09 * (t - 0.5) * 2, color=SLATE, lw=0.6, ls=(0, (2, 1.4)), zorder=5)
tx(x0 + 0.28, cy + 0.355, r"transform $g$")
n = 8
dd = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
A = np.exp(-dd / 1.6) + rng.random((n, n)) * 0.25
Q = 0.6 * np.exp(-dd / 3) + rng.random((n, n)) * 0.2
Q = (Q + Q.T) / 2
for k, (M_, cm, l) in enumerate(((A, palb, r"$A$"), (Q, pale, r"$Q$"))):
    pic(M_, cx + 0.11 + k * 0.37, cy + 0.165, 0.26, 0.26, cm, INK)
    tx(cx + 0.24 + k * 0.37, cy + 0.085, l, INK, S8)
tx(cx + 1.19, cy + 0.205, "check with")
tx(cx + 1.19, cy + 0.095, "messages only")

# 4 reliability -----------------------------------------------------------------------------------------------
px, py, pw, ph = 1.81, cy, 1.08, ch
box(px, py, pw, ph, TEAL, "Reliability", "4")
bb = py + 0.36
z = np.r_[rng.random(5) * 0.25 + 0.08, rng.random(6) * 0.3 + 0.7, rng.random(6) * 0.25 + 0.08]
mem = []
r_ = 0.15
for q in z:
    r_ = 0.75 * r_ + 0.25 * q
    mem.append(r_)
for i, q in enumerate(z):
    ax.add_patch(
        Rectangle((px + 0.085 + i * 0.0535, bb), 0.041, q * 0.47, fc=tint(TEAL, 0.30), ec=TEAL, lw=0.4, zorder=5)
    )
ax.plot(px + 0.1055 + np.arange(17) * 0.0535, bb + np.array(mem) * 0.47, color=BRICK, lw=1.4, zorder=7)
ax.plot([px + 0.08, px + pw - 0.08], [bb, bb], color=INK, lw=0.6, zorder=6)
tx(px + 0.09, py + 0.945, "deviation", TEAL, ha="left")
tx(px + pw - 0.08, py + 0.945, "average", BRICK, ha="right")
tx(px + pw / 2, py + 0.245, "repeated deviation")
tx(px + pw / 2, py + 0.13, "weakens the update")

# 5 six estimators ----------------------------------------------------------------------------------------------
ex, ey, ew = 3.14, cy, 1.80
eh = T0 - ey
box(ex, ey, ew, eh, PLUM, "Estimators", "5")
lx = ex + 0.64
[tx(ex + a, ey + eh - 0.265, s) for a, s in ((0.775, "predict"), (1.165, "update"), (1.57, "truncate"))]
ly = []
for k, (nm, c, sd) in enumerate(
    (("balanced", PLUM, 0.85), ("high trust", NAVY, 0.55), ("low trust", TEAL, 1.15), ("no memory", SLATE, 1.0))
):
    y = ey + eh - 0.565 - k * 0.265
    ly.append(y + 0.085)
    tx(ex + 0.08, y + 0.085, nm, c, ha="left")
    bell(lx, y, 0.31, 0.17, c, 0, sd)
    bell(lx + 0.39, y, 0.31, 0.17, c, 0.8, sd * 0.8)
    bell(lx + 0.78, y, 0.31, 0.17, c, 0.8, sd * 0.8, cut=0.9)
    ax.plot([lx - 0.02, lx + 1.11], [y, y], color=c, lw=0.5, zorder=6)
    [small((lx + q + 0.075, y + 0.09), (lx + q - 0.005, y + 0.09), c) for q in (0.315, 0.705)]
zx, zy, zw, zh = ex + 0.07, ey + 0.475, ew - 0.14, 0.72
ax.add_patch(
    FancyBboxPatch(
        (zx, zy),
        zw,
        zh,
        boxstyle="round,pad=0,rounding_size=.04",
        fc="white",
        ec=PLUM,
        lw=0.7,
        ls=(0, (3, 1.6)),
        zorder=4,
    )
)
th = np.linspace(0, 2 * np.pi, 9)[:-1] + 0.2
P_ = np.c_[zx + 0.355 + 0.275 * np.cos(th), zy + 0.295 + 0.225 * np.sin(th)]
for i in range(8):
    for j in range(i):
        on = 2 in (i, j)
        ax.plot(
            *zip(P_[i], P_[j]),
            color=BRICK if on else PLUM,
            lw=0.9 if on else 0.3 + 0.5 * rng.random(),
            alpha=0.75 if on else 0.4,
            zorder=5
        )
for i in range(8):
    ax.add_patch(
        Circle(
            P_[i], 0.048, fc=tint(BRICK, 0.25) if i == 2 else "white", ec=BRICK if i == 2 else PLUM, lw=0.9, zorder=7
        )
    )
bell(zx + 0.74, zy + 0.27, 0.40, 0.24, PLUM, 0, 0.95, cut=0.25)
bell(zx + 1.23, zy + 0.27, 0.38, 0.24, PLUM, -0.7, 0.75)
small((zx + 1.24, zy + 0.38), (zx + 1.12, zy + 0.38), PLUM, 9)
tx(zx + 0.94, zy + 0.185, "truncate")
tx(zx + 1.42, zy + 0.185, "match")
flow(
    [(zx + 1.42, zy + 0.125), (zx + 1.42, zy + 0.055), (zx + 0.94, zy + 0.055), (zx + 0.94, zy + 0.128)],
    PLUM,
    0.8,
    r=0.035,
)
tx(zx + 0.07, zy + 0.64, "expectation propagation", PLUM, ha="left")
y = ey + 0.075
tx(ex + 0.08, y + 0.285, "past hours", FOREST, ha="left")
tx(ex + 1.02, y + 0.285, "daily profile", OCHRE, ha="left")
for q in range(3):
    ox = ex + 0.13 + q * 0.28
    N_ = [
        (ox + 0.08, y + 0.19),
        (ox + 0.02, y + 0.10),
        (ox + 0.14, y + 0.10),
        (ox - 0.01, y + 0.01),
        (ox + 0.05, y + 0.01),
        (ox + 0.11, y + 0.01),
        (ox + 0.17, y + 0.01),
    ]
    for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        ax.plot(*zip(N_[a], N_[b]), color=FOREST, lw=0.8, zorder=6)
    for a in N_:
        ax.add_patch(Circle(a, 0.018, fc="white", ec=FOREST, lw=0.8, zorder=7))
ax.plot(ex + 1.03 + t * 0.68, y + 0.10 + 0.07 * np.sin(4 * np.pi * (t - 0.12)), color=OCHRE, lw=1.4, zorder=6)

# 7 field ----------------------------------------------------------------------------------------------------
ox, oy, ow, oh = 5.27, cy, 1.84, 1.09
box(ox, oy, ow, oh, NAVY, "All sensors, each hour", "7")
g = np.linspace(0, 1, 60)
XX, YY = np.meshgrid(g, g)
F_ = np.exp(-((XX - 0.65) ** 2 + (YY - 0.6) ** 2) / 0.07) + 0.55 * np.exp(-((XX - 0.22) ** 2 + (YY - 0.28) ** 2) / 0.05)
mx, my, mw, mh = ox + 0.09, oy + 0.09, 0.72, 0.72
ax.contourf(mx + XX * mw, my + YY * mh, F_, 9, cmap=pale, zorder=4)
ax.add_patch(Rectangle((mx, my), mw, mh, fc="none", ec=NAVY, lw=0.6, zorder=6))
pts = np.array(
    [
        [0.62, 0.66],
        [0.24, 0.27],
        [0.80, 0.14],
        [0.14, 0.62],
        [0.40, 0.82],
        [0.86, 0.84],
        [0.46, 0.42],
        [0.62, 0.36],
        [0.12, 0.90],
        [0.88, 0.50],
        [0.45, 0.12],
        [0.30, 0.50],
        [0.72, 0.92],
    ]
)
for q, (a, b) in enumerate(pts):
    ax.add_patch(
        Circle(
            (mx + a * mw, my + b * mh),
            0.024 if q > 2 else 0.034,
            fc="white",
            ec=INK if q > 2 else [BRICK, NAVY, FOREST][q],
            lw=0.6 if q > 2 else 1.4,
            zorder=7,
        )
    )
for k, (c, y_) in enumerate(((BRICK, 0.70), (NAVY, 0.45), (FOREST, 0.20))):
    flow(
        [
            (mx + pts[k, 0] * mw + 0.034, my + pts[k, 1] * mh),
            (mx + mw + 0.04, my + pts[k, 1] * mh),
            (mx + mw + 0.04, oy + y_),
            (ox + 0.925, oy + y_),
        ],
        c,
        0.7,
        r=0.03,
        head=False,
        z=6,
    )
    v = 0.05 * np.sin(2 * np.pi * (t * 1.7 + k * 0.3)) + 0.018 * np.sin(2 * np.pi * t * 6 + k)
    wd = 0.032 + 0.026 * np.abs(np.sin(np.pi * t * 1.3 + k))
    qx = ox + 0.93 + t * 0.83
    ax.fill_between(qx, oy + y_ + v - wd, oy + y_ + v + wd, color=c, alpha=0.18, lw=0, zorder=5)
    ax.plot(qx, oy + y_ + v, color=c, lw=1.2, zorder=6)

# 6 gating network --------------------------------------------------------------------------------------------------
fx, fw = 5.27, 1.84
fy = oy + oh + 0.15
fh = T0 - fy
box(fx, fy, fw, fh, FOREST, "Gating network", "6")
yy = fy + np.array([0.855, 0.685, 0.515, 0.345])
c1, c2, c3 = fx + 0.22, fx + 0.61, fx + 0.99
hx = fx + 1.23
cols = [PLUM, NAVY, TEAL, SLATE, FOREST, OCHRE]
for a in yy:
    for b in yy:
        ax.plot([c1, c2], [a, b], color=FOREST, lw=0.45, alpha=0.55, zorder=5)
for a in yy:
    for q in range(3):
        ax.add_patch(
            Rectangle(
                (c1 - 0.10 + q * 0.05, a - 0.05),
                0.044,
                0.10,
                fc=tint([PLUM, NAVY, TEAL][q], 0.22 + 0.25 * rng.random()),
                ec=INK,
                lw=0.35,
                zorder=7,
            )
        )
    ax.add_patch(Circle((c2, a), 0.052, fc="white", ec=FOREST, lw=0.9, zorder=7))
    ax.plot([c2 + 0.055, c3 - 0.09], [a, a], color=FOREST, lw=0.8, zorder=6)
    ax.add_patch(
        FancyBboxPatch(
            (c3 - 0.085, a - 0.05),
            0.17,
            0.10,
            boxstyle="round,pad=0,rounding_size=.025",
            fc=tint(FOREST, 0.12),
            ec=FOREST,
            lw=0.9,
            zorder=7,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (c3 + 0.055, a + 0.048),
            (c3 - 0.055, a + 0.048),
            connectionstyle="arc3,rad=.95",
            arrowstyle="-|>,head_width=1.3,head_length=2",
            mutation_scale=1,
            lw=0.7,
            color=BRICK,
            zorder=8,
        )
    )
    ax.plot([c3 + 0.09, hx], [a, a], color=FOREST, lw=0.8, zorder=6)
    u = hx
    for q, cc in zip(rng.dirichlet(np.ones(6) * 1.6), cols):
        ax.add_patch(Rectangle((u, a - 0.05), q * 0.50, 0.10, fc=tint(cc, 0.42), ec="white", lw=0.4, zorder=7))
        u += q * 0.50
    ax.add_patch(Rectangle((hx, a - 0.05), 0.50, 0.10, fc="none", ec=FOREST, lw=0.7, zorder=8))
for a, s1, s2 in (
    (c1 - 0.01, "one", "sensor"),
    (c2 + 0.01, "all", "sensors"),
    (c3 + 0.01, "past", "hours"),
    (hx + 0.25, "correction", "and width"),
):
    tx(a, fy + 0.195, s1)
    tx(a, fy + 0.085, s2)
tx(fx + 0.10, fy + 1.045, "shared recurrent net", ha="left")
tx(hx + 0.25, fy + 1.045, "weights")

# connections ------------------------------------------------------------------------------------------------
yr = gy + 0.60
my_ = cy + ch + 0.085
flow([(gx + gw, yr), (rx, yr)], BRICK, 1.6)
port(rx + rw, yr, NAVY, 0.027)
for y in ly:
    fan((rx + rw, yr), (ex - 0.018, y), NAVY, 0.9, 0.8)
    fan((3.055, my_), (ex - 0.018, y - 0.065), OCHRE, 0.9, 0.9)
    port(ex, y, NAVY)
    port(ex, y - 0.065, OCHRE)
flow([(cx + 0.75, cy + ch), (cx + 0.75, my_), (3.06, my_)], OCHRE, 1.3, head=False)
flow([(3.03, my_ + 0.003), (3.03, ey + 0.24), (ex, ey + 0.24)], OCHRE, 1.1)
flow([(px + pw, py + 0.84), (ex, py + 0.84)], TEAL, 1.3)
flow([(ex, py + 0.67), (px + pw, py + 0.67)], PLUM, 1.1)
flow([(rx + 0.98, ry), (rx + 0.98, py + ph)], NAVY, 1.2)
flow([(cx + cw, cy + 0.56), (px, cy + 0.56)], OCHRE, 1.2)
for y, c in zip(ly + [ey + 0.28, ey + 0.15], cols):
    port(ex + ew, y, c, 0.025, tint(c, 0.3))
    for a in yy:
        fan((ex + ew + 0.025, y), (c1 - 0.105, a), c, 0.75, 0.55)
flow([(fx + 1.48, fy), (fx + 1.48, oy + oh)], FOREST, 1.6)
flow([(fx + 1.26, fy), (fx + 1.26, oy + oh)], FOREST, 0.9)
flow(
    [(cx + 1.19, cy), (cx + 1.19, 0.03), (ox - 0.20, 0.03), (ox - 0.20, oy + 0.06), (ox, oy + 0.06)], OCHRE, 1.1, r=0.03
)
flow([(ox, oy + 0.84), (ex + ew, oy + 0.84)], NAVY, 1.3)
tx(
    ex + ew + 0.175,
    oy + 0.66,
    "next\nhour",
    NAVY,
    linespacing=0.95,
    bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.95),
)
finish(fig, "fig2_method")
