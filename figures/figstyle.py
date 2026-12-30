"""Shared look of the figures. Width = \\textwidth of an IEEE two-column page (516 pt); positions are given in inches.
Each script writes its PDF into work/results/figures:  python fig1_problem.py"""

import os, glob, json, numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "monty"))
from paths import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(HERE + "/Inter-*.ttf"):
    fm.fontManager.addfont(f)  # static TrueType files of the font Inter, if they were put beside this script
FONT = "Inter" if any(f.name == "Inter" for f in fm.fontManager.ttflist) else "DejaVu Sans"
W = 516 / 72.27
FS, FM, FL = 7.6, 8.2, 8.8  # ticks, notes, axis labels; panel letters 10 pt = body text
NAVY, BRICK, OCHRE, FOREST, SLATE, PLUM, TEAL, TAN, INK, IVORY = (
    "#1F3A63",
    "#A3322C",
    "#B8791F",
    "#3B6C50",
    "#5F6B78",
    "#6B4873",
    "#24717D",
    "#9C8050",
    "#1D2430",
    "#FBF8F0",
)
TXT = {OCHRE: "#875A10", TAN: "#715A2E"}
GRID = "#DDD9CE"  # darker shades for text in the two light hues


def tc(c):
    return TXT.get(c, c)


DOMS = ["PM2.5", "Temperature", "Hospital", "Traffic", "Load"]
DN = {"PM2.5": "PM2.5", "Temperature": "Temp.", "Hospital": "Hosp.", "Traffic": "Traffic", "Load": "Load"}
DC = dict(zip(DOMS, (BRICK, OCHRE, FOREST, NAVY, PLUM)))
DM = dict(zip(DOMS, "os^Dv"))
DL = dict(zip(DOMS, ("-", (0, (5, 1.2)), (0, (3, 1.1, 1, 1.1)), (0, (1.4, 0.9)), (0, (6, 1, 1.2, 1, 1.2, 1)))))
heat = LinearSegmentedColormap.from_list("heat", ["#FBF6E9", "#F1DDB0", "#E1B06A", "#C97644", "#A3322C", "#5E1626"])
cool = LinearSegmentedColormap.from_list("cool", ["#FBF8F0", "#D3E0E5", "#93B3C2", "#4E7F9A", "#1F3A63"])
div = LinearSegmentedColormap.from_list(
    "div", ["#1F3A63", "#5E88A3", "#BCD0D8", "#FBF8F0", "#EAC4A6", "#C2604A", "#7E1F24"]
)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": FM,
        "axes.labelsize": FL,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "axes.labelpad": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.9,
        "legend.labelspacing": 0.25,
        "legend.borderpad": 0,
        "legend.borderaxespad": 0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.linewidth": 1.2,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
    }
)
_Z = np.load(RESULTS + "/figure_data.npz")
_J = json.loads(str(_Z["json"]))


class Data:
    """numbers of one figure: arrays and scalars by name"""

    def __init__(self, f):
        self.__dict__.update(_J.get(f, {}))
        self.__dict__.update(
            {
                k.split("/")[1]: _Z[k].astype(float) if _Z[k].dtype.kind == "f" else _Z[k]
                for k in _Z.files
                if k.startswith(f + "/")
            }
        )


def canvas(h):
    fig = plt.figure(figsize=(W, h))
    fig.H = h
    return fig


def axes(fig, x, y, w, h):
    return fig.add_axes([x / W, y / fig.H, w / W, h / fig.H])


def note(fig, x, y, s, **k):
    return fig.text(x / W, y / fig.H, s, **{**dict(fontsize=FM, va="center"), **k})


def letter(fig, x, y, s):
    return fig.text(x / W, y / fig.H, s, fontsize=10, fontweight="bold", ha="left", va="bottom")


def tint(c, a):
    r = np.array(to_rgb(c))
    return tuple(1 - (1 - r) * a)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)


def bare(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def idw(pos, v, gx, gy, p=2.5, s=0.35):
    d = np.sqrt((gx[..., None] - pos[:, 0]) ** 2 + (gy[..., None] - pos[:, 1]) ** 2 + s**2)
    w = d**-p
    return (w * v).sum(-1) / w.sum(-1)


def finish(fig, name):
    fig.savefig(f"{RESULTS}/figures/{name}.pdf", dpi=600)
    plt.close(fig)
