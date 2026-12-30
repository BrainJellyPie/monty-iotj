"""Fig. 1: sensor network with one message per hour: python fig1_problem.py"""

from figstyle import *

d = Data("f1")
N = d.N
H = 2.58
fig = canvas(H)
L, wd, top, bot, gap = 0.64, 3.27, H - 0.205, 0.345, 0.055
h = (top - bot - 3 * gap) / 4
last = None
for k, (n, Z) in enumerate((("True", d.truth), ("Named", None), ("Silence\nignored", d.kf), ("MONTY", d.monty))):
    y = top - (k + 1) * h - k * gap
    ax = axes(fig, L, y, wd, h)
    ours = n == "MONTY"
    if Z is None:
        t, s = np.where(d.sent)
        ax.scatter(
            t / 24,
            s,
            c=d.truth[t, s],
            cmap=heat,
            vmin=0,
            vmax=d.vmax,
            marker="s",
            s=2.5,
            lw=0.15,
            ec="#8A6A4A",
            rasterized=True,
        )
        ax.set_xlim(0, 28)
        ax.set_ylim(-0.5, N - 0.5)
        for i in range(N):
            ax.axhline(i, color="#ECE8DC", lw=0.35, zorder=0)
    else:
        im = ax.imshow(
            Z.T,
            aspect="auto",
            origin="lower",
            cmap=heat,
            vmin=0,
            vmax=d.vmax,
            extent=(0, 28, -0.5, N - 0.5),
            interpolation="nearest",
            rasterized=True,
        )
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
        s.set_color(SLATE)
    ax.set_yticks([])
    ax.set_xticks(range(0, 29, 7))
    ax.tick_params(labelbottom=k == 3, length=2.2 if k == 3 else 0)
    note(fig, L - 0.05, y + h / 2, n, ha="right", fontsize=FL, color=BRICK if ours else INK, linespacing=1.0)
ax.set_xlabel("Day", labelpad=0)
letter(fig, 0.03, top + 0.015, "a")
note(fig, L, top + 0.095, f"{N} sensors, one message per hour", fontsize=FM)
cax = axes(fig, L + wd + 0.06, bot, 0.07, top - bot)
cb = fig.colorbar(im, cax=cax, extend="max", extendfrac=0.025)
cb.outline.set_linewidth(0.5)
cb.ax.tick_params(length=1.8, pad=1.2)
cb.set_label("PM2.5 (µg/m³)", labelpad=1)
# mean field and mean error
mw, mx = 0.775, 4.755
c0 = (d.pos.max(0) + d.pos.min(0)) / 2
ex = max(np.abs(d.pos - c0).max() * 1.12, 4)
gx, gy = np.meshgrid(c0[0] + np.linspace(-ex, ex, 160), c0[1] + np.linspace(-ex, ex, 160))
for k, (n, v, cm, lo, up) in enumerate(
    (
        ("Mean", d.mean, heat, d.vm0, d.vm1),
        ("Bias, ignored", d.eK, div, -d.vb, d.vb),
        ("Bias, MONTY", d.eM, div, -d.vb, d.vb),
    )
):
    x = mx + k * (mw + 0.025)
    ax = axes(fig, x, top - mw, mw, mw)
    F = idw(d.pos, v, gx, gy)
    cs = ax.contourf(gx, gy, np.clip(F, lo, up), np.linspace(lo, up, 15), cmap=cm, extend="both")
    cs.set_rasterized(True)
    ax.contour(gx, gy, F, np.linspace(lo, up, 8), colors="white", linewidths=0.35, alpha=0.8, linestyles="solid")
    ax.scatter(
        *d.pos.T,
        c=np.clip(v, lo, up),
        cmap=cm,
        vmin=lo,
        vmax=up,
        s=10,
        ec="white" if k == 0 else INK,
        lw=0.6 if k == 0 else 0.45,
        zorder=3,
    )
    ax.set_xlim(c0[0] - ex, c0[0] + ex)
    ax.set_ylim(c0[1] - ex, c0[1] + ex)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(SLATE)
        s.set_linewidth(0.6)
    note(fig, x + mw / 2, top + 0.075, n, ha="center", fontsize=FM, color=BRICK if k == 2 else INK)
    if k < 2:
        cx = axes(fig, x, top - mw - 0.075, mw if k == 0 else 2 * mw + 0.025, 0.04)
        cc = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(lo, up), cm), cax=cx, orientation="horizontal")
        cc.outline.set_linewidth(0.4)
        cc.set_ticks([6, 9, 12] if k == 0 else [-4, 0, 4])
        cx.tick_params(length=1.5, pad=0.8)
letter(fig, 4.57, top + 0.015, "b")
# reports per sensor and error distribution
hh = top - mw - 0.385 - bot
ax = axes(fig, 5.0, bot, 0.93, hh)
ax.bar(np.arange(1, N + 1), d.share, width=0.82, color=tint(NAVY, 0.62), lw=0)
ax.plot(np.arange(1, N + 1), d.share2, color=BRICK, lw=1.4)
ax.text(0.97, 0.93, "maximum", transform=ax.transAxes, color=NAVY, ha="right", va="top", fontsize=FS)
ax.text(0.97, 0.72, "MONTY", transform=ax.transAxes, color=BRICK, ha="right", va="top", fontsize=FS)
ax.set_xlabel("Sensor, ranked", labelpad=0)
ax.set_ylabel("Named (%)")
ax.set_xlim(0.2, N + 0.8)
ax.set_xticks([1, 10, 20, 30])
ax.set_yticks([0, 10, 20])
grid(ax)
letter(fig, 4.57, bot + hh + 0.02, "c")
ax = axes(fig, 6.17, bot, 0.94, hh)
x = (d.bins[1:] + d.bins[:-1]) / 2
for y, m, c, ls, lw in ((d.hK, d.dK, NAVY, (0, (4, 1.2)), 1.2), (d.hM, d.dM, BRICK, "-", 1.4)):
    ax.fill_between(x, y, color=c, alpha=0.16, lw=0)
    ax.plot(x, y, color=c, lw=lw, ls=ls)
    ax.plot([m] * 2, [0, np.interp(m, x, y)], color=c, lw=1.0, ls=(0, (1.2, 1)))
ax.axvline(0, color=INK, lw=0.5)
ax.set_xlim(-1.3, 1.9)
ax.set_ylim(0, None)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([-1, 0, 1])
ax.set_xlabel("Error (log units)", labelpad=0)
ax.text(1.0, 0.97, "MONTY", transform=ax.transAxes, color=BRICK, ha="right", va="top")
ax.text(1.0, 0.77, "ignored", transform=ax.transAxes, color=NAVY, ha="right", va="top")
letter(fig, 6.03, bot + hh + 0.02, "d")
finish(fig, "fig1_problem")
