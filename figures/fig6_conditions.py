"""Fig. 6: other operating conditions: python fig6_conditions.py"""

from figstyle import *

d = Data("f6")
H = 2.56
fig = canvas(H)
bot, top = 0.345, H - 0.33
h2 = (top - bot - 0.47) / 2
XS = [0.44, 2.20, 3.96, 5.72]
w = 1.38
yt = top - h2
ST = {
    "MONTY": (BRICK, "o", "-"),
    "MONTY, 6 h rest": (TEAL, "D", "-"),
    "Truncated Kalman": (NAVY, "^", (0, (4, 1.1))),
    "Robust Kalman": (SLATE, "v", (0, (1.3, 0.9))),
    "Extra Trees": (OCHRE, "s", (0, (4, 1, 1.2, 1))),
    "Round robin": (FOREST, "P", (0, (2.4, 1))),
}


def line(ax, x, y, m, big=None):
    big = "MONTY" in m if big is None else big
    c, mk, ls = ST[m]
    ax.plot(
        x,
        y,
        color=c,
        ls=ls,
        lw=1.6 if big else 1.1,
        marker=mk,
        ms=4 if big else 3.6,
        mec="white",
        mew=0.4,
        zorder=5 if big else 3,
    )


def curve(ax, st, ticks, name, x0, extra=()):
    for m in ("Extra Trees", "Robust Kalman", "Truncated Kalman", *extra, "MONTY"):
        v = np.array(d.curves[st]["in turn" if m == "Round robin" else m])
        x = np.arange(len(v))
        ax.fill_between(x, v[:, 1], v[:, 2], color=ST[m][0], alpha=0.10, lw=0)
        line(ax, x, v[:, 0], m)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlabel(name)
    grid(ax)
    ax.axvline(x0, color=TAN, lw=5, alpha=0.22, zorder=0)


def lab(k, r, s):
    letter(fig, XS[k] - 0.41, (top if r == 0 else bot + h2) + 0.015, s)


ax = axes(fig, XS[0], yt, w, h2)
curve(ax, "k", ["1", "2", "3", "5"], "Readings per hour", 0, ("Round robin",))
ax.set_ylabel("Relative error", fontsize=FM)
ax.set_yticks([0.5, 1, 1.5], ["0.5", "1.0", "1.5"])
lab(0, 0, "a")
ax = axes(fig, XS[1], yt, w, h2)
curve(ax, "loss", ["0", "10", "20", "30", "50"], "Lost messages (%)", 0)
ax.set_yticks([1, 1.5], ["1.0", "1.5"])
lab(1, 0, "b")
ax = axes(fig, XS[2], yt, w, h2)
curve(ax, "heard hour", ["0", "5", "10", "20", "30"], "Sensors not heard (%)", 0)
ax.set_yticks([1, 1.5], ["1.0", "1.5"])
lab(2, 0, "c")
ax = axes(fig, XS[3], yt, w, h2)
curve(ax, "days", ["3", "5", "7", "10", "14"], "Commissioning days", 4)
ax.set_yticks([1, 1.5, 2], ["1.0", "1.5", "2.0"])
lab(3, 0, "d")
ax = axes(fig, XS[0], bot, w, h2)
for n, m in (
    ("high Robust Kalman 2", "Robust Kalman"),
    ("high Truncated Kalman 2", "Truncated Kalman"),
    ("high MONTY 2", "MONTY"),
    ("high MONTY 6", "MONTY, 6 h rest"),
):
    line(ax, range(4), [v[0] for v in d.fault[n]], m)
ax.set_xticks(range(4), ["0", "1", "2", "4"])
ax.set_ylabel("Relative error", fontsize=FM)
ax.set_xlabel("Faulty sensors")
ax.set_yticks([1, 2, 3])
grid(ax)
lab(0, 1, "e")
ax = axes(fig, XS[1] + 0.14, bot, w - 0.14, h2)
ax.set_ylabel("Error / profile", fontsize=FM)
for n, m in (("Truncated Kalman", "Truncated Kalman"), ("in turn", "Round robin"), ("MONTY", "MONTY")):
    line(ax, range(4), d.grow[n], m)
ax.set_xticks(range(4), ["20", "40", "80", "160"])
ax.set_xlabel("Number of sensors")
ax.set_yticks([0.4, 0.45, 0.5], ["0.40", "0.45", "0.50"])
grid(ax)
lab(1, 1, "f")
ax = axes(fig, XS[2] + 0.08, bot, w - 0.08, h2)
ax.set_ylabel("Error / profile", fontsize=FM)
for m in ("Extra Trees", "Robust Kalman", "Truncated Kalman", "MONTY"):
    line(ax, range(1, 7), d.long[m], m)
ax.set_xticks(range(1, 7))
ax.set_xlabel("Month of operation")
ax.set_yticks([0.4, 0.5, 0.6, 0.7], ["0.4", "0.5", "0.6", "0.7"])
grid(ax)
lab(2, 1, "g")
ax = axes(fig, XS[3] + 0.10, bot, w - 0.10, h2)
for k, q in enumerate(DOMS):
    a = np.array(d.rest[q])
    y = k + np.linspace(-0.27, 0.27, len(a))[np.argsort(np.argsort(a))]
    ax.scatter(a, y, s=7, color=DC[q], marker=DM[q], alpha=0.75, lw=0, zorder=3)
    ax.plot([d.restm[q]] * 2, [k - 0.38, k + 0.38], color=INK, lw=1.4, zorder=4)
ax.axvline(0, color=INK, lw=0.7)
ax.set_ylim(4.6, -0.6)
ax.set_yticks(range(5), [DN[k] for k in DOMS])
bare(ax)
ax.set_xticks([-60, -40, -20, 0])
ax.set_xlabel("Change by resting (%)")
ax.grid(axis="x", color=GRID, lw=0.5)
lab(3, 1, "h")
fig.legend(
    handles=[
        Line2D([], [], color=c, marker=mk, ls=ls, lw=1.3, ms=4, mec="white", mew=0.4, label=m)
        for m, (c, mk, ls) in ST.items()
    ],
    loc="upper left",
    bbox_to_anchor=(0.30 / W, 1 - 0.02 / H),
    ncol=6,
    handlelength=2.0,
    columnspacing=1.1,
)
finish(fig, "fig6_conditions")
