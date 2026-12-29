"""Draw the README figure from the two nominal curves and their computed roots."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent / "studies"


def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def draw():
    curves = table("path_prediction/results/curves.csv")
    roots = {float(r["L_um"]): float(r["sphere_udd"])
             for r in table("sigma_zero/results/geometry.csv")}
    navy, grey, grid = "#142e46", "#536a7a", "#d6e1e5"
    teal, orange = "#00756e", "#ae4814"
    plt.rcParams.update({"font.size": 12, "text.color": navy, "axes.labelcolor": navy,
                         "xtick.color": grey, "ytick.color": grey})
    fig, ax = plt.subplots(figsize=(10.8, 4.75), dpi=160)
    fig.subplots_adjust(left=.123, right=.966, bottom=.166, top=.80)
    fig.text(.046, .91, "Predicted zero crossing", fontsize=18, weight="bold")
    fig.text(.962, .915, "DP model    /    σ = 10 μm    /    t = 5 s", ha="right", color=grey)
    a, b = roots[5.5], roots[7.75]
    ax.set(xlim=(19.2, 20.2), ylim=(-.012, .012),
           xlabel="Distance between path midpoints, D (μm)", ylabel="Corrected correlation, Z")
    ax.set_yticks([-.010, -.005, 0, .005, .010])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:+.3f}".replace("-", "−") if y else "0"))
    ax.tick_params(length=0, pad=8, labelsize=11)
    ax.xaxis.labelpad = 9
    ax.yaxis.labelpad = 8
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, lw=.8)
    ax.axhline(0, color=grey, lw=1.15)
    ax.axvspan(a, b, color="#edf4f5", zorder=-1)
    x = [float(r["D"]) for r in curves]
    for key, L, color, style, offset in (
        ("A", 5.5, teal, "-", (-12, -24)), ("B", 7.75, orange, (0, (5, 2)), (12, 16))
    ):
        y = [float(r[key + "_nominal"]) for r in curves]
        ax.plot(x, y, color=color, lw=2.7, ls=style, label=f"{key}    L = {L} μm")
        d = roots[L]
        ax.vlines(d, 0, .0084, color=color, ls=(0, (2, 3)), lw=1.2)
        ax.plot(d, 0, "o" if key == "A" else "D", color=color, mec="white", mew=1.4, ms=9)
        ax.annotate(f"{d:.6f}", (d, 0), xytext=offset, textcoords="offset points",
                    ha="right" if key == "A" else "left", color=color, weight="bold")
    ax.annotate("", (b, .0084), (a, .0084), arrowprops=dict(arrowstyle="<->", color=navy, lw=1.4))
    ax.text((a+b)/2, .0094, f"+{b-a:.6f} μm", weight="bold", ha="center",
            bbox=dict(facecolor="#edf4f5", edgecolor="none", pad=1))
    ax.legend(loc="upper right", facecolor="white", framealpha=1, edgecolor="none",
              labelcolor="linecolor", handlelength=2.8)
    fig.savefig(HERE / "zero_shift.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
