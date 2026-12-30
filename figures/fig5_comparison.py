"""Fig. 5: comparison with 20 methods in 31 networks: python fig5_comparison.py"""

from figstyle import *

d = Data("f5")
K = len(d.methods)
RH = 0.1085
bot = 0.345
H = bot + K * RH + 0.185
fig = canvas(H)
top = bot + K * RH
Z = d.Z
nn = set(d.neural)
X0, BW = 0.95, 0.90
cw = np.array([0.312, 0.306, 0.306, 0.312, 0.294, 0.28])
ce = np.r_[0, np.cumsum(cw)]
cm_ = (ce[1:] + ce[:-1]) / 2
TW = ce[-1]
ax = axes(fig, X0, bot, TW, top - bot)
ax.pcolormesh(
    ce,
    np.arange(K + 1) - 0.5,
    np.clip(Z / Z.min(0), 1, 2.1),
    vmin=1,
    vmax=2.1,
    cmap=LinearSegmentedColormap.from_list("q", ["#E9B5A0", "#F3D9C4", "#FAF4E8", "#E2EAED", "#C3D5DE", "#A9C2D0"]),
)
ax.set_xlim(0, TW)
ax.set_ylim(K - 0.5, -0.5)
for i in range(K):
    for j in range(6):
        ax.text(cm_[j], i + 0.04, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=7.1)
    if i:
        ax.axhline(i - 0.5, color="white", lw=0.8)
for j in range(1, 6):
    ax.axvline(ce[j], color="white", lw=2.0 if j == 5 else 0.8)
ax.set_xticks(cm_, [DN[k] for k in DOMS] + ["All"], fontsize=7.0)
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=1.5)
ax.set_yticks([])
[s.set_visible(False) for s in ax.spines.values()]
for i, m in enumerate(d.methods):
    note(
        fig,
        X0 - 0.05,
        top - (i + 0.52) * RH,
        {"Balanced filter": "Single filter", "Temporal MF": "Temporal factors"}.get(m, m),
        ha="right",
        fontsize=7.3,
        color=BRICK if m in ("MONTY", "Balanced filter") else (PLUM if m in nn else INK),
        fontstyle="italic" if m in nn else "normal",
    )
note(fig, X0 + TW / 2, 0.09, "Error relative to the profile", ha="center", fontsize=FL)
note(fig, 0.03, 0.09, "classical,", fontsize=FS)
note(fig, 0.515, 0.09, "neural", fontsize=FS, color=PLUM, fontstyle="italic")
letter(fig, 0.03, top + 0.015, "a")
# b: change against each compared method
BX = X0 + TW + 0.08
ax = axes(fig, BX, bot, BW, top - bot)
ax.set_ylim(K - 0.5, -0.5)
ax.axvline(0, color=INK, lw=0.7)
for i, (m, c, c2, c3) in enumerate(zip(d.methods, d.change, d.change2, d.change3)):
    if i % 2 == 0:
        ax.axhspan(i - 0.5, i + 0.5, color="#F7F3E9", lw=0, zorder=0)
    if c is None:
        ax.scatter(0, i, marker="D", s=22, color=BRICK, zorder=5, clip_on=False)
        continue
    h = PLUM if m in nn else NAVY
    ax.plot(c[1:], [i, i], color=h, lw=3.0, alpha=0.30, solid_capstyle="butt")
    ax.scatter(c[0], i, s=16, color=h, ec="white", lw=0.5, zorder=4, marker="^" if m in nn else "o")
    if c2 is not None:
        ax.plot(c2[1:], [i, i], color=TEAL, lw=1.1, zorder=4)
        ax.scatter(c2[0], i, s=13, fc="white", ec=TEAL, lw=0.9, zorder=5, marker="D")
    if c3 is not None:
        ax.scatter(c3[0], i, s=20, color=OCHRE, lw=1.1, zorder=6, marker="x")
bare(ax)
ax.set_yticks([])
ax.set_xlim(-66, 4)
ax.set_xticks([-50, -25, 0])
ax.set_xlabel("Change (%)")
ax.grid(axis="x", color=GRID, lw=0.5)
letter(fig, BX, top + 0.015, "b")
# c: each period against the best compared method
RX = BX + BW + 0.52
hc = 0.92
yc = top + 0.04 - hc
ax = axes(fig, RX, yc, 0.93, hc)
dom = np.array(d.dom)
for q in DOMS:
    k = dom == q
    ax.scatter(d.p1[k], d.pm[k], s=13, color=DC[q], marker=DM[q], ec="white", lw=0.35, zorder=3)
l = [min(d.p1.min(), d.pm.min()) * 0.85, max(d.p1.max(), d.pm.max()) * 1.15]
ax.plot(l, l, color=INK, lw=0.7)
ax.fill_between(l, l, l[0], color=BRICK, alpha=0.05, lw=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(l)
ax.set_ylim(l)
tk = [0.1, 0.3, 1]
ax.set_xticks(tk, tk)
ax.set_yticks(tk, tk)
ax.minorticks_off()
ax.set_xlabel(d.one, labelpad=0.5)
ax.set_ylabel("MONTY", labelpad=0, color=BRICK)
letter(fig, RX - 0.40, top + 0.015, "c")
# d: rule, silence, and training in other networks
DX = RX + 0.93 + 0.52
ax = axes(fig, DX, yc, W - DX - 0.03, hc)
for k, r in enumerate(("maximum", "resting")):
    for j, (m, c, ht) in enumerate(
        (
            ("filter, ignored", NAVY, "...."),
            ("filter, used", NAVY, ""),
            ("complete, ignored", BRICK, "...."),
            ("complete, used", BRICK, ""),
        )
    ):
        v, lo, hi = d.fact[f"{r}, {m}"]
        x = k * 4.6 + j
        ax.bar(x, v, width=0.88, fc=tint(c, 0.20 if ht else 0.50), ec=c, lw=0.6, hatch=ht, zorder=2)
        ax.plot([x, x], [lo, hi], color=INK, lw=0.9, zorder=3)
        ax.text(
            x,
            0.018,
            f"{v:.2f}",
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=INK,
            zorder=4,
            bbox=dict(fc=tint(c, 0.20 if ht else 0.50), ec="none", pad=0.4),
        )
ax.set_xticks([1.5, 6.1], ["maximum", "resting"], fontsize=FS)
ax.tick_params(axis="x", length=0)
ax.set_yticks([0, 0.2, 0.4, 0.6], ["0.0", "0.2", "0.4", "0.6"])
ax.set_ylim(0, 0.84)
ax.set_xlabel("Rule of the gateway", labelpad=0.5)
ax.set_ylabel("Error", labelpad=1)
grid(ax)
letter(fig, DX - 0.37, top + 0.015, "d")
ax.legend(
    handles=[
        mpl.patches.Patch(fc=tint(NAVY, 0.5), ec=NAVY, lw=0.6, label="filter"),
        mpl.patches.Patch(fc=tint(BRICK, 0.5), ec=BRICK, lw=0.6, label="complete"),
        mpl.patches.Patch(fc="white", ec=INK, lw=0.6, hatch="....", label="ignored"),
    ],
    loc="upper right",
    bbox_to_anchor=(1.02, 1.13),
    ncol=3,
    handlelength=0.7,
    handletextpad=0.25,
    columnspacing=0.4,
    fontsize=7.1,
)
# e: networks
he = yc - 0.32 - 0.20 - bot
ax = axes(fig, RX, bot, W - RX - 0.03, he)
n = len(d.red)
hat = dict(zip(DOMS, ("", "////", "....", "\\\\\\\\", "xxxx")))
for i, (v, q) in enumerate(zip(d.red, d.netdom)):
    ax.bar(i, v, width=0.8, color=tint(DC[q], 0.62 if q == "PM2.5" else 0.5), ec=DC[q], lw=0.5, hatch=hat[q], zorder=2)
ax.scatter(range(n), d.red1, s=11, fc="white", ec=TEAL, lw=0.9, zorder=4, marker="D")
ax.axhline(0, color=INK, lw=0.7)
ax.set_xlim(-0.7, n - 0.3)
ax.set_xticks([0, 9, 19, 30], ["1", "10", "20", "31"])
ax.set_yticks([-60, -40, -20, 0])
ax.set_ylim(-64, 4)
ax.set_xlabel("Network, sorted")
ax.set_ylabel("Change (%)", labelpad=0)
grid(ax)
letter(fig, RX - 0.40, bot + he + 0.02, "e")
hd = [Line2D([], [], marker=DM[q], ls="", ms=4.0, color=DC[q], label=DN[q]) for q in DOMS]
fig.legend(
    handles=hd,
    loc="lower left",
    bbox_to_anchor=((RX - 0.20) / W, (bot + he + 0.035) / H),
    ncol=5,
    handletextpad=-0.2,
    columnspacing=0.45,
)
finish(fig, "fig5_comparison")
