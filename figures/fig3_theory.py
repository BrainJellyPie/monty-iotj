"""Fig. 3: information in one message: python fig3_theory.py"""

from figstyle import *
from scipy.stats import norm

d = Data("f3")
H = 1.36
fig = canvas(H)
bot, top = 0.345, H - 0.175
h = top - bot
NC = {"100": (PLUM, "^"), "30": (BRICK, "o"), "10": (OCHRE, "s")}
# a: likelihood of the common level
ax = axes(fig, 0.16, bot, 1.42, h)
u = np.linspace(-4.2, 3.2, 500)
f0 = norm.pdf(u)
ls = norm.logpdf(-u) + 29 * norm.logcdf(-u)
f1 = np.exp(ls - ls.max())
f1 /= np.trapezoid(f1, u)
ax.fill_between(u, f0, color=NAVY, alpha=0.13, lw=0)
ax.plot(u, f0, color=NAVY, lw=1.2, ls=(0, (4, 1.2)))
ax.fill_between(u, f1, color=BRICK, alpha=0.18, lw=0)
ax.plot(u, f1, color=BRICK, lw=1.4)
ax.axvline(-d.a30, color=INK, lw=0.8, ls=(0, (1.2, 1)))
ax.set_xlim(-4.2, 3.2)
ax.set_ylim(0, 1.12)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([-4, -2, 0, 2])
ax.set_xlabel("Level minus report (SD)")
ax.text(-1.45, 0.82, "silence used", color=BRICK)
ax.text(0.95, 0.36, "ignored", color=NAVY)
ax.text(-d.a30 - 0.14, 1.0, "expected", fontsize=FS, ha="right")
letter(fig, 0.03, top + 0.01, "a")
# b: information of one message
ax = axes(fig, 2.02, bot, 1.40, h)
ax.fill_between(d.N, 1, d.I, color=BRICK, alpha=0.10, lw=0)
ax.semilogx(d.N, d.I, color=BRICK, lw=1.4, zorder=3)
ax.scatter(d.mcN, d.mc, s=15, fc="white", ec=BRICK, lw=1.0, zorder=4)
ax.axhline(1, color=NAVY, lw=1.2, ls=(0, (4, 1.2)))
ax.set_xlim(1, 330)
ax.set_ylim(0, 9.6)
ax.set_xticks([1, 10, 100], ["1", "10", "100"])
ax.set_yticks([0, 3, 6, 9])
ax.set_xlabel("Sensors N")
ax.set_ylabel("Information", labelpad=2)
ax.text(8.5, 6.0, "maximum", color=BRICK, ha="center")
ax.text(310, 1.5, "random", color=NAVY, ha="right")
grid(ax)
letter(fig, 1.70, top + 0.01, "b")
# c: error over all sensors
ax = axes(fig, 3.86, bot, 1.40, h)
ax.axhline(1, color=FOREST, lw=1.2, ls=(0, (4, 1.2)))
ax.axhline(2**0.5, color=NAVY, lw=1.2, ls=(0, (1.4, 0.9)))
ax.semilogx(d.en, d.ei, color=SLATE, lw=1.3)
ax.semilogx(d.en, d.eu, color=BRICK, lw=1.6, zorder=4)
ax.set_xlim(2, 1000)
ax.set_ylim(0.25, 3.6)
ax.set_xticks([2, 10, 100, 1000], ["2", "10", "100", "1000"])
ax.set_yticks([1, 2, 3])
ax.set_xlabel("Sensors N")
ax.set_ylabel("Relative error", labelpad=2)
grid(ax)
ax.text(6.4, 2.45, "silence\nignored", color=SLATE, ha="center", linespacing=0.92)
ax.text(960, 1.60, "random", color=NAVY, ha="right")
ax.text(960, 0.42, "silence used", color=BRICK, ha="right", va="bottom")
letter(fig, 3.54, top + 0.01, "c")
# d: one dominant sensor
ax = axes(fig, 5.70, bot, 1.40, h)
for n, (c, mk) in NC.items():
    ax.plot(d.d, d.cap[n], color=c, lw=1.3, marker=mk, markevery=2, ms=3.6, mec="white", mew=0.4, zorder=3)
    ax.plot(d.d, d.rest[n], color=c, lw=1.1, ls=(0, (3, 1.4)), zorder=2)
ax.legend(
    handles=[
        Line2D([], [], color=c, marker=mk, ms=3.8, mec="white", mew=0.4, lw=1.3, label=f"N = {n}")
        for n, (c, mk) in NC.items()
    ],
    loc="upper right",
    bbox_to_anchor=(1.02, 1.12),
    handlelength=1.2,
    labelspacing=0.08,
)
ax.set_xlim(0, 6)
ax.set_ylim(0, 9.6)
ax.set_yticks([0, 3, 6, 9])
ax.set_xlabel("Offset of one sensor (SD)")
ax.set_ylabel("Information", labelpad=2)
grid(ax)
letter(fig, 5.38, top + 0.01, "d")
finish(fig, "fig3_theory")
