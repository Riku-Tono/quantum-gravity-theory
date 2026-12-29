"""図を作る。曲線は sources.py の式、目印の値は results/summary.json から読む。実機データは含まない。

実行: py -3.14 -B white_floor/figures.py   （先に run.py を実行しておく）
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

import floor as f
import sources as src

OUT = f.HERE / "results"
UM = 1e-6
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"           # 分類色は決まった順に割り当てる
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]             # 温度の順に薄い青から濃い青へ

installed = {x.name for x in font_manager.fontManager.ttflist}
JP = next((n for n in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP") if n in installed), None)
plt.rcParams.update({"font.family": [JP or "sans-serif"], "font.size": 10, "axes.unicode_minus": False,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, which="both")
    ax.minorticks_off()


def fig_knobs(summary):
    """A 配置（5.5 μm）での局所率 γ を、気体の圧力と温度の関数として描く。"""
    legacy = f.cs.FLOOR_G * f.damp(5.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=160, sharey=True)
    p = np.geomspace(1e-17, 1e-13, 200)
    ax1.plot(p, src.gas_rate(p, 4.0), color=BLUE, linewidth=2)
    notes = summary["origin_notes"]
    marks = [("BASE (2017) の上限", notes["gas_rate_base"], (8, -16)), (r"$1\times10^{-15}$ Pa", notes["gas_rate_at_1e15Pa"], (10, -12)),
             ("Gabrielse (1990) の上限", notes["gas_rate_gabrielse"], (-12, 10))]
    for name, rate, off in marks:
        x = src.gas_pressure(rate, 4.0)
        ax1.plot([x], [rate], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax1.annotate(name, (x, rate), xytext=off, textcoords="offset points", fontsize=9, color=INK,
                     ha="right" if off[0] < 0 else "left", va="center")
    ax1.set(xscale="log", yscale="log", xlim=(1e-17, 1e-13), ylim=(1e-6, 1.0), xlabel="ヘリウムの圧力（Pa、4 K 換算）",
            ylabel="位相緩和率 γ（s$^{-1}$）")
    ax1.set_title("残留気体（経路間隔に依らない）", fontsize=10.5, loc="left", color=INK)

    t = np.linspace(3.0, 14.0, 300)
    d = f.damp(5.5) * (10 * UM) ** 2
    curves = [("熱光子の散乱（周囲の温度）", src.bb_scatter(t) * d, BLUE),
              ("放出・損失大（粒子の内部温度）", src.bb_absorb(t, 1e-4) * d, ORANGE),
              ("放出・高純度（粒子の内部温度）", src.bb_absorb(t, src.im_beta(1e-5)) * d, AQUA)]
    for name, y, color in curves:
        ax2.plot(t, y, color=color, linewidth=2)
        ax2.annotate(name, (t[-1], y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK,
                     va="center", ha="left")
    ax2.set(yscale="log", xlim=(3, 14), xlabel="温度（K）")
    ax2.set_title("熱放射（経路間隔の 2 乗に比例）", fontsize=10.5, loc="left", color=INK)
    for ax in (ax1, ax2):
        style(ax)
        ax.axhline(legacy, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax1.text(1.25e-17, legacy * 1.35, f"仮置き γ = {legacy:.4f} s$^{{-1}}$", color=INK2, fontsize=9, va="bottom")
    fig.suptitle("白色フロアの起源ごとの大きさ：A 配置（経路間隔 5.5 μm）での γ", x=0.012, ha="left", fontsize=12, color=INK)
    fig.text(0.012, 0.012, "仮定したモデルでの計算（一様な誘電体球、等方な熱放射、分子流の気体）。実機の測定値ではない。",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 0.83, 0.95))
    fig.savefig(OUT / "fig1_origin_rates.png")
    plt.close(fig)


def fig_coherence():
    """熱光子の散乱による位相雑音の 2 粒子間の相関係数 c/γ と、仮置きの距離則。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    dist = np.linspace(5.0, 40.0, 141)
    ax.axvspan(18.5, 21.0, color="#efefef", linewidth=0)
    ax.text(19.75, 1.06, "測定に使う D", ha="center", va="bottom", fontsize=9, color=INK2)
    for temp, color in zip((4.0, 6.0, 8.0, 10.0), RAMP):
        y = np.array([src.bb_coherence(x * UM, temp) for x in dist])
        ax.plot(dist, y, color=color, linewidth=2)
        ax.annotate(f"周囲 {temp:g} K", (dist[-1], y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9.5,
                    color=INK, va="center")
    legacy = f.cs.FLOOR_C / f.cs.FLOOR_G * 2 ** (-(dist - 10) / 10)
    ax.plot(dist, legacy, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(5.6, 0.13, "これまでの仮置き\n（10 μm ごとに半減）", fontsize=9, color=INK2, va="center")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set(xlim=(5, 40), ylim=(-0.25, 1.15), xlabel="2 粒子の間隔 D（μm）", ylabel="相関係数 c / γ")
    style(ax)
    ax.set_title("熱光子の散乱が作る位相雑音は、2 粒子でどれだけそろうか", loc="left", fontsize=12, color=INK, pad=14)
    fig.text(0.012, 0.012, "仮定したモデルでの計算（レイリー散乱、等方な熱放射）。気体の衝突と熱放射の放出は c = 0。実機の測定値ではない。",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 0.84, 1))
    fig.savefig(OUT / "fig2_scatter_coherence.png")
    plt.close(fig)


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    fig_knobs(summary)
    fig_coherence()
    print("図 2 枚を保存")


if __name__ == "__main__":
    main()
