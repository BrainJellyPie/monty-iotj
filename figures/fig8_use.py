"""Fig. 8: intervals and use of the estimates: python fig8_use.py"""

from figstyle import *

d = Data("f8")
H = 2.52
fig = canvas(H)
bot, top = 0.345, H - 0.30
h = top - bot
lab = lambda y, s: letter(fig, y, top + 0.015, s)
DASH = (0, (3, 1.6))
fig.legend(
    handles=[
        Line2D([], [], color=DC[k], marker=DM[k], ls=DL[k], lw=1.0, ms=3.6, mec="white", mew=0.3, label=DN[k])
        for k in DOMS
    ],
    loc="upper left",
    bbox_to_anchor=(0.02 / W, 1 - 0.03 / H),
    ncol=5,
    handlelength=1.9,
    columnspacing=0.55,
    handletextpad=0.4,
)
# a: reliability
ax = axes(fig, 0.44, bot, 1.42, h)
ax.plot([0, 100], [0, 100], color=INK, lw=0.8, ls=DASH)
for k in DOMS:
    ax.plot(d.lev, d.covd[k], color=DC[k], lw=0.8, ls=DL[k], zorder=3)
for n, c, mk in (("Kalman filter", SLATE, "v"), ("Truncated Kalman", NAVY, "s"), ("MONTY", BRICK, "o")):
    ax.plot(
        d.lev, d.cov[n], color=c, lw=1.8 if n == "MONTY" else 1.2, marker=mk, ms=3.6, mec="white", mew=0.4, zorder=4
    )
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Nominal interval (%)")
ax.set_ylabel("Truth inside (%)")
ax.text(5, 91, "MONTY", color=BRICK)
ax.text(5, 82, "thin: by domain", fontsize=FS)
ax.text(99, 12, "Truncated Kalman", color=NAVY, ha="right")
ax.text(99, 3.5, "Kalman filter", color=SLATE, ha="right")
lab(0.03, "a")
# b: spread against error
h2 = (h - 0.47) / 2
ax = axes(fig, 2.42, top - h2, 1.09, h2)
l = [0.07, 2.4]
ax.plot(l, l, color=INK, lw=0.8, ls=DASH)
for k in DOMS:
    v = np.array(d.bins[k])
    ax.plot(v[:, 0], v[:, 1], color=DC[k], lw=0.9, ls=DL[k], marker=DM[k], ms=3.2, mec="white", mew=0.3, zorder=3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(l)
ax.set_ylim(l)
ax.set_xticks([0.1, 0.3, 1], [0.1, 0.3, 1])
ax.set_yticks([0.1, 0.3, 1], [0.1, 0.3, 1])
ax.minorticks_off()
ax.set_xlabel("Predicted spread")
ax.set_ylabel("Actual error", labelpad=1)
lab(1.98, "b")
# c: CRPS
ax = axes(fig, 2.42, bot, 1.09, h2)
short = {"Truncated Kalman": "Trunc. Kalman"}
for k, (m, v) in enumerate(d.crps.items()):
    c = BRICK if m == "MONTY" else NAVY
    ax.barh(k, v, color=tint(c, 0.30), ec=c, lw=0.6, height=0.78)
    ax.text(0.008, k + 0.03, short.get(m, m), fontsize=7.1, va="center", color=c if m == "MONTY" else INK)
ax.set_ylim(5.55, -0.55)
ax.set_yticks([])
ax.set_xticks([0, 0.1, 0.2, 0.3])
ax.set_xlabel("CRPS / profile error")
ax.set_xlim(0, 0.358)
ax.grid(axis="x", color=GRID, lw=0.5)
letter(fig, 1.98, bot + h2 + 0.015, "c")
# d: share of sensors above the limit
ax = axes(fig, 4.01, bot, 1.30, h)
rg = np.random.default_rng(0)
jt = lambda v: np.clip(v + rg.uniform(-1.6, 1.6, len(v)), 0, 100)
ax.scatter(jt(d.x), jt(d.y), s=3, color="#C97644", alpha=0.22, lw=0, rasterized=True)
ax.plot([0, 100], [0, 100], color=INK, lw=0.8, ls=DASH)
for v, c, mk, l in ((d.md, BRICK, "o", "MONTY"),):
    v = np.array(v)
    ax.plot(
        v[:, 0],
        v[:, 1],
        color=c,
        lw=1.5 if c == BRICK else 1.1,
        marker=mk,
        ms=4.0,
        mec="white",
        mew=0.5,
        clip_on=False,
        zorder=5,
        ls="-" if c == BRICK else (0, (4, 1.1)),
    )
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xlabel("True share above limit (%)")
ax.set_ylabel("Estimated share (%)")
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([0, 25, 50, 75, 100])
ax.text(3, 92, "daily mean", fontsize=FS)
ax.text(3, 84, "> 15 µg/m³", fontsize=FS)
lab(3.62, "d")
# e: next sensors to watch
ax = axes(fig, 5.83, bot, 1.23, h)
ST = {"MONTY": (BRICK, "o"), "Extra Trees": (OCHRE, "s"), "Truncated Kalman": (NAVY, "^"), "Profile": (SLATE, "v")}
for k, q in enumerate(DOMS):
    v = [d.top5[m][q] for m in d.top5]
    ax.plot([min(v), max(v)], [k, k], color="#D5CFBF", lw=2.0, zorder=1, solid_capstyle="butt")
    for m in list(d.top5)[::-1]:
        c, mk = ST.get(m, (PLUM, "D"))
        ax.scatter(
            d.top5[m][q],
            k + {"MONTY": 0, "Profile": 0, "Extra Trees": -0.22, "Truncated Kalman": 0.15}.get(m, 0.32),
            s=34 if m == "MONTY" else 19,
            color=c,
            marker=mk,
            ec="white",
            lw=0.4,
            zorder=5 if m == "MONTY" else 3,
        )
ax.set_yticks(range(5), [DN[k] for k in DOMS])
ax.set_ylim(4.5, -0.6)
bare(ax)
ax.set_xlim(56, 80.5)
ax.set_xticks([60, 70, 80])
ax.set_xlabel("Top five found (%)")
ax.grid(axis="x", color=GRID, lw=0.5)
lab(5.43, "e")
fig.legend(
    handles=[
        Line2D(
            [],
            [],
            ls="",
            marker=ST.get(m, (PLUM, "D"))[1],
            color=ST.get(m, (PLUM, "D"))[0],
            ms=4.2,
            label=short.get(m, m),
        )
        for m in d.top5
    ],
    loc="upper right",
    bbox_to_anchor=(1 - 0.02 / W, 1 - 0.03 / H),
    ncol=5,
    handletextpad=-0.3,
    columnspacing=0.2,
)
finish(fig, "fig8_use")
