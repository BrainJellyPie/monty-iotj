"""Fig. 4: rules of the gateway and length of the messages: python fig4_messages.py"""

from figstyle import *

d = Data("f4")
H = 2.20
fig = canvas(H)
bot, top = 0.345, H - 0.30
h = top - bot
# a: messages with the silence ignored, used, and with the complete receiver
ax = axes(fig, 0.72, bot, 1.62, h)
R = [
    ("robin", None, "round robin", "robin"),
    ("mean", None, "network\nmean", "mean"),
    ("pc", None, "first com-\nponent", "pc"),
    ("max | ignored", "max | read", "maximum", "max"),
    ("rest2 | ignored", "rest2 | read", "maximum,\nresting", "rest2"),
]
for k, (p, q, n, f) in enumerate(R):
    v, lo, hi = d.rules[p]
    one = q is None
    c = NAVY if not one else OCHRE if p == "robin" else FOREST
    ax.plot([lo, hi], [k, k], color=c, lw=4.2, alpha=0.24, solid_capstyle="butt", zorder=2)
    ax.scatter(v, k, s=34, color=c, ec="white", lw=0.7, zorder=4, marker="s" if not one else "D")
    if not one:
        w, lo2, hi2 = d.rules[q]
        ax.plot([lo2, hi2], [k, k], color=BRICK, lw=4.2, alpha=0.24, solid_capstyle="butt", zorder=2)
        ax.annotate(
            "",
            (w + 0.007, k),
            (v - 0.007, k),
            arrowprops=dict(arrowstyle="-|>,head_width=.14,head_length=.24", color=SLATE, lw=0.9, shrinkA=2, shrinkB=2),
        )
        ax.scatter(w, k, s=42, color=BRICK, ec="white", lw=0.7, zorder=5)
    if f:
        ax.scatter(
            d.full[f][0], k + 0.30, s=62, marker="*", color=BRICK if not one else c, ec="white", lw=0.5, zorder=6
        )
ax.axvline(d.rules["robin"][0], color=OCHRE, lw=0.9, ls=(0, (3, 1.6)), zorder=1)
ax.set_yticks(range(5), [x[2] for x in R], fontsize=FS, linespacing=0.92)
ax.set_ylim(-0.45, 4.95)
ax.set_xlim(0.37, 0.70)
ax.set_xticks([0.4, 0.5, 0.6])
ax.set_xlabel("Error over all sensors")
ax.grid(axis="x", color=GRID, lw=0.5)
bare(ax)
ax.text(d.rules["rest2 | ignored"][0] - 0.012, 4.62, "silence ignored", color=NAVY)
ax.text(d.rules["rest2 | read"][0] + 0.012, 4.62, "used", color=BRICK, ha="center", va="baseline")
ax.scatter(0.560, 0.30, s=62, marker="*", color=SLATE, ec="white", lw=0.5)
ax.text(0.576, 0.30, "complete", fontsize=FS, va="center")
ax.text(0.576, -0.02, "receiver", fontsize=FS, va="center")
letter(fig, 0.03, top + 0.01, "a")
# b: dominance
ax = axes(fig, 2.86, bot, 1.30, h)
x = np.arange(4)
for n, c, mk, ls, lab, (tx, ty, ha) in (
    ("max | read", NAVY, "s", (0, (4, 1.1)), "maximum", (1.55, 27, "right")),
    ("rest2 | read", BRICK, "o", "-", "resting", (1.5, -19, "center")),
):
    v = np.array(d.dq[n])
    ax.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=0.14, lw=0)
    ax.plot(x, v[:, 0], color=c, ls=ls, lw=1.4, marker=mk, ms=4.4, mec="white", mew=0.5, zorder=4)
    ax.text(tx, ty, lab, color=c, ha=ha)
ax.axhline(0, color=OCHRE, lw=1.0, ls=(0, (3, 1.6)))
ax.text(3.15, 2.2, "round robin", color=tc(OCHRE), fontsize=FS, ha="right")
ax.set_xticks(x, [f"{v:.0f}" for v in d.top2])
ax.set_xlim(-0.2, 3.2)
ax.set_ylim(-28, 58)
ax.set_yticks([-20, 0, 20, 40])
ax.set_xlabel("Top two sensors (%)")
ax.set_ylabel("Change of the error (%)", labelpad=1)
grid(ax)
letter(fig, 2.46, top + 0.01, "b")
# c, d: error against the length of the message
ST = {
    "vector": (SLATE, "v", (0, (1.3, 0.9)), "all readings"),
    "components": (FOREST, "P", (0, (4, 1, 1.2, 1)), "components"),
    "robin": (OCHRE, "D", (0, (4, 1.1)), "round robin"),
    "MONTY": (BRICK, "o", "-", "MONTY"),
}
for q, (x0, yl, k, lt) in enumerate(((4.62, "Error over all sensors", 1, "c"), (6.10, "Error of the maximum", 2, "d"))):
    ax = axes(fig, x0, bot, 1.00, h)
    for n, (c, mk, ls, l) in ST.items():
        v = np.array(d.bits[n])
        ax.semilogx(
            v[:, 0],
            v[:, k],
            color=c,
            ls=ls,
            lw=1.7 if n == "MONTY" else 1.2,
            marker=mk,
            ms=4.6 if n == "MONTY" else 4,
            mec="white",
            mew=0.5,
            zorder=5 if n == "MONTY" else 3,
        )
    v = np.array(d.bits["both"])[0]
    ax.scatter(v[0], v[k], s=34, marker="X", color=PLUM, ec="white", lw=0.5, zorder=7, clip_on=False)
    ax.axvspan(9, 16, color=TAN, alpha=0.20, lw=0, zorder=0)
    ax.set_xlim(7, 110)
    ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
    ax.minorticks_off()
    ax.set_xlabel("Bits per hour")
    ax.set_ylabel(yl, labelpad=1)
    grid(ax)
    letter(fig, x0 - (0.36 if q == 0 else 0.43), top + 0.01, lt)
    ax.set_ylim((0.2, 0.72) if q == 0 else (-0.04, 1.1))
    ax.set_yticks(
        [0.2, 0.3, 0.4, 0.5, 0.6, 0.7] if q == 0 else [0, 0.25, 0.5, 0.75, 1.0],
        None if q == 0 else ["0.00", "0.25", "0.50", "0.75", "1.00"],
    )
fig.legend(
    handles=[
        Line2D([], [], color=c, marker=mk, ls=ls, lw=1.4, ms=5.2 if mk == "X" else 4.2, mec="white", mew=0.4, label=l)
        for c, mk, ls, l in list(ST.values())[::-1][:1]
        + [(PLUM, "X", "", "MONTY with maximum")]
        + list(ST.values())[::-1][1:]
    ],
    loc="upper right",
    bbox_to_anchor=(1 - 0.02 / W, 1 - 0.02 / H),
    ncol=5,
    handlelength=1.4,
    columnspacing=0.55,
    handletextpad=0.25,
)
finish(fig, "fig4_messages")
