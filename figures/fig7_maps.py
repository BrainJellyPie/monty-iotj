"""Fig. 7: maps and time series of three networks: python fig7_maps.py"""

from figstyle import *
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from matplotlib.collections import LineCollection

H = 2.62
fig = canvas(H)
mw = 0.705
top = H - 0.345
xs = [0.20, 2.575, 4.95]
bot = 0.345
UN = ["µg/m³", "°C", "mph"]
TK = [[4, 8], [21, 21.6], [63, 66]]
for q in range(3):
    d = Data(f"f7{q}")
    pos = d.pos
    ext = np.abs(pos).max() * 1.16
    road = d.dom == "Traffic"
    gx, gy = np.meshgrid(np.linspace(-ext, ext, 150), np.linspace(-ext, ext, 150))
    x0 = xs[q]
    for k, (n, v) in enumerate(zip((f"Mean ({UN[q]})", "Trunc. Kalman", "MONTY"), d.V)):
        lo, up = (
            (np.quantile(v, 0.02), np.quantile(v, 0.98))
            if k == 0
            else ((0.3, 1.0) if d.dom == "PM2.5" else (0.08, 0.28) if d.dom == "Temperature" else (0.4, 1.0))
        )
        cm = (heat.reversed() if road else heat) if k == 0 else cool
        x = x0 + k * (mw + 0.03)
        ax = axes(fig, x, top - mw, mw, mw)
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_xticks([])
        ax.set_yticks([])
        if road:
            ax.set_facecolor(IVORY)
            t = minimum_spanning_tree(cdist(pos, pos)).tocoo()
            seg, col = [], []
            for a, b in zip(t.row, t.col):
                w = np.linspace(0, 1, 13)
                L = pos[a] + (pos[b] - pos[a]) * w[:, None]
                seg += list(np.stack([L[:-1], L[1:]], 1))
                col += list(v[a] + (v[b] - v[a]) * (w[1:] + w[:-1]) / 2)
            ax.add_collection(LineCollection(seg, colors="#8A8272", lw=4.8, capstyle="round", zorder=1))
            lc = LineCollection(seg, cmap=cm, lw=3.6, capstyle="round", zorder=2)
            lc.set_array(np.array(col))
            lc.set_clim(lo, up)
            ax.add_collection(lc)
        else:
            F = idw(pos, v, gx, gy, s=ext * 0.04)
            cs = ax.contourf(gx, gy, np.clip(F, lo, up), np.linspace(lo, up, 14), cmap=cm, extend="both")
            cs.set_rasterized(True)
            ax.contour(gx, gy, F, np.linspace(lo, up, 7), colors="white", linewidths=0.35, alpha=0.8)
        ax.scatter(
            *pos.T,
            c=np.clip(v, lo, up),
            cmap=cm,
            vmin=lo,
            vmax=up,
            s=9 if not road else 7.5,
            ec="white" if k == 0 or np.median(v) > (lo + up) / 2 else INK,
            lw=0.5 if k == 0 or np.median(v) > (lo + up) / 2 else 0.4,
            zorder=3,
        )
        ax.scatter(*pos[d.ring], s=42, fc="none", ec=INK, lw=1.0, zorder=4)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(SLATE)
            s.set_linewidth(0.6)
        note(fig, x + mw / 2, top + 0.068, n, ha="center", fontsize=FS, color=BRICK if k == 2 else INK)
        if k < 2:
            cx = axes(fig, x, top - mw - 0.075, mw if k == 0 else 2 * mw + 0.03, 0.04)
            cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(lo, up), cm), cax=cx, orientation="horizontal")
            cb.outline.set_linewidth(0.4)
            tk = TK[q] if k == 0 else ([0.4, 0.6, 0.8], [0.1, 0.15, 0.2, 0.25], [0.6, 0.8])[q]
            cb.set_ticks(tk, labels=[f"{t:g}" for t in tk])
            cx.tick_params(length=1.5, pad=0.8)
    letter(fig, x0 - 0.17, H - 0.185, "abc"[q])
    note(fig, x0, H - 0.105, f"{d.name}, {len(pos)} sensors")
    # one sensor that is rarely named
    if q == 2:
        continue
    hh = top - mw - 0.385 - bot
    ax = axes(fig, x0 + 0.07, bot, 3 * mw + 0.06 - 0.12, hh)
    t = np.arange(len(d.truth)) / 24
    b0, b1 = np.minimum(d.lo, d.hi), np.maximum(d.lo, d.hi)
    ax.fill_between(t, b0, b1, color=BRICK, alpha=0.17, lw=0)
    ax.plot(t, d.truth, color=NAVY, lw=1.5, zorder=3)
    ax.plot(t, d.base, color=OCHRE, lw=0.8, ls=(0, (3, 1)), zorder=4)
    ax.plot(t, d.monty, color=BRICK, lw=0.9, zorder=5)
    y0, y1 = min(b0.min(), d.truth.min(), d.base.min()), max(b1.max(), d.truth.max(), d.base.max())
    ax.set_xlim(0, 14)
    ax.set_xticks(range(0, 15, 2))
    ax.set_xlabel("Day", labelpad=0)
    ax.set_ylim(y0 - 0.03 * (y1 - y0), y1 + 0.20 * (y1 - y0))
    grid(ax)
    ax.set_yticks([[0, 10, 20], [10, 20, 30, 40], [30, 50, 70]][q])
    ax.text(0.012, 0.985, f"{UN[q]}, named in {d.share:.1f}% of hours", transform=ax.transAxes, va="top", fontsize=FS)
    letter(fig, x0 - 0.17, bot + hh + 0.02, "def"[q])
    if q == 0:
        fig.legend(
            handles=[
                Line2D([], [], color=NAVY, lw=1.6, label="true"),
                Line2D([], [], color=BRICK, lw=1.1, label="MONTY"),
                Line2D([], [], color=OCHRE, lw=1.0, ls=(0, (3, 1)), label="trunc. Kalman"),
            ],
            loc="lower left",
            bbox_to_anchor=((x0 + 0.12) / W, (bot + hh + 0.02) / H),
            handlelength=1.5,
            ncol=3,
            columnspacing=0.7,
        )
# f: error against the share of hours in which a sensor is named
d = Data("f7")
x0 = xs[2]
hh = top - mw - 0.385 - bot
ax = axes(fig, x0 + 0.16, bot, 3 * mw + 0.06 - 0.19, hh)
x = np.arange(5)
for m, c, mk, ls in (
    ("Extra Trees", OCHRE, "s", (0, (4, 1, 1.2, 1))),
    ("Kalman filter", SLATE, "v", (0, (1.3, 0.9))),
    ("Truncated Kalman", NAVY, "^", (0, (4, 1.1))),
    ("MONTY", BRICK, "o", "-"),
):
    ax.plot(
        x,
        d.by[m],
        color=c,
        ls=ls,
        lw=1.7 if m == "MONTY" else 1.1,
        marker=mk,
        ms=4,
        mec="white",
        mew=0.4,
        zorder=4,
        label=m.replace("Truncated", "Trunc."),
    )
ax.set_xticks(x, ["<0.5", "0.5–2", "2–5", "5–10", ">10"])
ax.set_xlabel("Share of hours named (%)", labelpad=0)
ax.set_ylabel("Error / profile", fontsize=FM, labelpad=1)
ax.set_ylim(0.3, 1.02)
ax.set_yticks([0.4, 0.6, 0.8], ["0.4", "0.6", "0.8"])
grid(ax)
letter(fig, x0 - 0.17, bot + hh + 0.02, "f")
ax.legend(
    loc="upper left", bbox_to_anchor=(-0.01, 1.10), ncol=2, handlelength=1.9, columnspacing=0.8, labelspacing=0.15
)
finish(fig, "fig7_maps")
