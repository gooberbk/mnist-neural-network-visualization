from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


IMAGES_DIR = Path(__file__).resolve().parents[1] / "images"

BLUE = "#2563eb"
BLUE_LIGHT = "#dbeafe"
BLUE_EDGE = "#1d4ed8"
GRAY = "#475569"
RED = "#dc2626"
GREEN = "#16a34a"
ORANGE = "#ea580c"


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_figure(fig, filename, dpi=200):
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGES_DIR / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def box(ax, x, y, width, height, text, facecolor=BLUE_LIGHT,
        edgecolor=BLUE_EDGE, fontsize=11, bold=False):
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.4,
        zorder=2,
    ))
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        zorder=3,
    )


def arrow(ax, start, end, color=GRAY, linewidth=1.6, linestyle="-",
          connectionstyle=None):
    props = {
        "arrowstyle": "-|>",
        "color": color,
        "lw": linewidth,
        "linestyle": linestyle,
        "shrinkA": 2,
        "shrinkB": 2,
    }
    if connectionstyle is not None:
        props["connectionstyle"] = connectionstyle
    ax.annotate("", xy=end, xytext=start, arrowprops=props)
