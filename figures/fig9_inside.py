"""Fig. 9: weights of the estimators and value of the parts: python fig9_inside.py"""

from figstyle import *

d = Data("f9")
H = 2.62
fig = canvas(H)
bot, top = 0.345, H - 0.33
NM = ["balanced", "high trust", "low trust", "no memory", "past hours", "profile"]
CC = [PLUM, NAVY, TEAL, SLATE, FOREST, OCHRE]
MK = "o^sDvX"
HT = ["", "////", "", "....", "\\\\\\\\", ""]
FA = [0.42, 0.34, 0.34, 0.30, 0.34, 0.38]
mpl.rcParams["hatch.linewidth"] = 0.35
day = np.arange(d.err.shape[1]) / 24
h1 = 0.70
h2 = top - bot - h1 - 0.16
ax = axes(fig, 0.45, top - h1, 2.16, h1)
for y, c, ls, lw in (
    (d.err[0], NAVY, (0, (4, 1)), 1.1),
    (d.err[1], OCHRE, (0, (1.4, 0.8)), 1.2),
    (d.err[2], BRICK, "-", 1.4),
):
    ax.plot(day, y, color=c, lw=lw, ls=ls)
    ax.fill_between(day, y, color=c, alpha=0.09, lw=0)
ax.set_xlim(0, 60)
ax.set_ylim(0, None)
ax.set_xticks(range(0, 61, 15))
ax.set_yticks([0, 1, 2, 3])
ax.tick_params(labelbottom=False)
ax.set_ylabel("Error", labelpad=4)
grid(ax)
ax.text(0.02, 0.97, "truncated Kalman, maximum", color=NAVY, va="top", transform=ax.transAxes, fontsize=FS)
ax.text(0.02, 0.77, "MONTY receiver, maximum", color=tc(OCHRE), va="top", transform=ax.transAxes, fontsize=FS)
ax.text(0.02, 0.57, "MONTY", color=BRICK, va="top", transform=ax.transAxes, fontsize=FS)
letter(fig, 0.03, top + 0.015, "a")
ax = axes(fig, 0.45, bot, 2.16, h2)
cu = np.r_[[np.zeros(len(day))], np.cumsum(d.S, 0)]
for k in range(6):
    ax.fill_between(day, cu[k], cu[k + 1], fc=tint(CC[k], FA[k]), ec=CC[k], lw=0, hatch=HT[k])
    ax.plot(day, cu[k + 1], color="white", lw=0.8)
ax.set_xlim(0, 60)
ax.set_ylim(0, 100)
ax.set_xticks(range(0, 61, 15))
ax.set_yticks([0, 50, 100])
ax.set_xlabel("Day of operation")
ax.set_ylabel("Weight (%)")
# b: weights by domain
ax = axes(fig, 3.14, bot, 1.22, top - bot)
for k, q in enumerate(DOMS):
    l = 0
    for j, v in enumerate(d.wd[q]):
        ax.barh(k, v, left=l, fc=tint(CC[j], FA[j]), ec=CC[j], lw=0.4, height=0.80, hatch=HT[j])
        l += v
ax.set_yticks(range(5), [DN[k] for k in DOMS])
ax.set_ylim(4.5, -0.5)
ax.set_xlim(0, 100)
ax.tick_params(axis="y", length=0)
ax.set_xticks([0, 50, 100])
ax.set_xlabel("Mean weight (%)")
letter(fig, 2.72, top + 0.015, "b")
hd = [mpl.patches.Patch(fc=tint(CC[k], FA[k]), ec=CC[k], lw=0.5, hatch=HT[k]) for k in range(6)]
fig.legend(handles=hd, labels=NM, loc="upper left", bbox_to_anchor=(0.30 / W, 1 - 0.03 / H), ncol=6, handlelength=1.6)
# c: update against long Gibbs chains
ax = axes(fig, 4.80, bot, 1.10, top - bot)
rg = np.random.default_rng(0)
for k, c in enumerate((SLATE, TAN, NAVY, BRICK)):
    v = d.gibbs[k]
    ax.scatter(
        k + rg.uniform(-0.27, 0.27, len(v)), v, s=4, color=c, marker="osD^"[k], alpha=0.45, lw=0, rasterized=True
    )
    ax.plot([k - 0.36, k + 0.36], [np.median(v)] * 2, color=INK, lw=1.5, zorder=4)
ax.axhline(d.mce, color=INK, lw=0.8, ls=(0, (3, 1.6)))
ax.set_yscale("log")
ax.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
ax.minorticks_off()
ax.set_xticks(range(4), ["none", "each\nalone", "one", "three"], fontsize=7.1, linespacing=0.92)
ax.text(2.5, -0.095, "passes", transform=ax.get_xaxis_transform(), fontsize=7.1, ha="center", va="center")
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.5, 3.5)
ax.set_ylabel("Distance to exact mean (SD)", labelpad=0)
grid(ax)
letter(fig, 4.40, top + 0.015, "c")
# e: contribution of the parts
ax = axes(fig, 6.61, bot, 0.50, top - bot)
K = len(d.rows)
n1 = 4
y = np.r_[np.arange(n1), np.arange(n1, K) + 0.9]
for k, (n, (m, lo, hi)) in enumerate(d.rows):
    c = BRICK if k < n1 else PLUM
    ax.barh(y[k], m, fc=tint(c, 0.42), ec=c, lw=0.5, height=0.74, zorder=2, hatch="" if k < n1 else "////")
    ax.plot([lo, hi], [y[k]] * 2, color=INK, lw=1.0, zorder=3)
ax.axvline(0, color=INK, lw=0.7)
ax.set_ylim(y[-1] + 0.6, -1.0)
ax.set_yticks(y, [r[0] for r in d.rows])
bare(ax)
ax.set_xlim(0, 62)
ax.set_xticks([0, 25, 50])
ax.set_xlabel("Increase (%)", loc="right")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.text(-0.02, -0.85, "complete", color=BRICK, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS)
ax.text(
    -0.02,
    n1 - 0.05,
    "single filter",
    color=PLUM,
    transform=ax.get_yaxis_transform(),
    ha="right",
    va="center",
    fontsize=FS,
)
letter(fig, 5.93, top + 0.015, "d")
finish(fig, "fig9_inside")
