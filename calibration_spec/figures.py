"""results/ の CSV から図を作る。すべて仮定した雑音モデルでの計算で、実機データは含まない。

実行: py -3.14 -B calibration_spec/figures.py   （先に run.py を実行しておく）
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / "results"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# 分類色は決まった順に割り当てる（青・橙・水色・黄）
COLOR = dict(floor="#257de0", vib="#f47230", cp_jitter="#00b894", cp_position="#f2a600")
COLOR.update(jitter=COLOR["cp_jitter"], white=COLOR["cp_position"])
NAME = dict(floor="白色フロア", vib="振動", cp_jitter="カシミール × 時刻ずれ", cp_position="カシミール × 位置雑音",
            jitter="交換時刻ずれ", white="相対位置の白色雑音")

installed = {f.name for f in font_manager.fontManager.ttflist}
JP = next((n for n in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP") if n in installed), None)
plt.rcParams.update({"font.family": [JP or "sans-serif"], "font.size": 10, "axes.unicode_minus": False,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def style(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_budget():
    rows = [r for r in read("budget.csv") if r["hardware"] == "基準"]
    fig, ax = plt.subplots(figsize=(9.6, 3.9), dpi=160)
    labels = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        labels.append(f"{r['config']} 配置  D = {float(r['D_um']):g} μm")
        pos = neg = 0.0
        for ch in ("floor", "vib", "cp_jitter", "cp_position"):
            v = 1e3 * float(r[ch])
            left = pos if v > 0 else neg + v
            ax.barh(y, abs(v), left=left, height=0.34, color=COLOR[ch], edgecolor="white", linewidth=2,
                    label=NAME[ch] if i == 0 else None)
            if v > 0:
                pos += v
            else:
                neg += v
        ax.text(pos + 0.25, y, f"正味 {1e3 * float(r['c_env']):+.2f}", va="center", ha="left", color=INK, fontsize=9.5)
    for x in (-0.18, 0.18):
        ax.axvline(x, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(0.45, len(rows) - 0.42, "許容される校正ずれ ±0.18", color=INK2, fontsize=9, va="center")
    ax.set_yticks(range(len(rows)), labels[::-1])
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_xlim(-23, 6.5)
    ax.set_xlabel("環境の相関率 c への寄与（×10$^{-3}$ s$^{-1}$）　負はカシミール差位相による逆相関")
    style(ax)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=9, handlelength=1.2, columnspacing=1.6)
    fig.suptitle("B 配置の近い側だけ、校正すべき相関率が一桁大きい", x=0.012, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.9, "雑音源ごとの内訳。UDD-64、時刻ずれ 10 ns、位置雑音 0.10 pm/√Hz、振動 f$^{-4}$ を仮定したシミュレーション",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig1_correlation_budget.png")
    plt.close(fig)


def fig_levels():
    rows = read("level_map.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=160, sharey=True)
    for ax, key in zip(axes, "AB"):
        for item in ("floor", "vib", "jitter", "white"):
            pts = [(float(r["level"]), 100 * float(r["tolerance"])) for r in rows
                   if r["config"] == key and r["item"] == item and r["tolerance"]]
            x, y = np.array(pts).T
            ax.plot(x, y, color=COLOR[item], linewidth=2, solid_capstyle="round", label=NAME[item])
            base = float(np.interp(0.0, np.log(x), y))
            ax.plot(1.0, base, "o", color=COLOR[item], markersize=7, markeredgecolor="white", markeredgewidth=2)
        ax.axvline(1.0, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.text(1.04, 78, "基準の装置", color=INK2, fontsize=9, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 2.0)
        ax.set_ylim(0.4, 100)
        ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0], ["0.1", "0.2", "0.5", "1", "2"])
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0.5%", "1%", "2%", "5%", "10%", "20%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel("その雑音の大きさ（基準 = 1）")
        ax.set_title(f"{key} 配置（経路間隔 {'5.5' if key == 'A' else '7.75'} μm）", loc="left", fontsize=10.5, color=INK)
        style(ax, "both")
    axes[0].set_ylabel("単独で予算を使い切る把握精度")
    axes[0].annotate("振動 ±9.8%", (1.0, 9.8), (0.33, 3.2), fontsize=9, color=INK,
                     arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1))
    axes[1].annotate("時刻ずれ ±2.1%", (1.0, 2.1), (0.3, 0.75), fontsize=9, color=INK,
                     arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1))
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.985, 0.875), frameon=False, fontsize=9,
               ncol=4, handlelength=1.6, columnspacing=1.6)
    fig.suptitle("雑音を下げるほど、知っておくべき精度は緩む", x=0.012, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.905, "校正時と本測定時でその項目だけがずれたとき、σ を 1% 以内に 95% の確率で収められる上限。線が途切れた先は 90% ずれても収まる",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(OUT / "fig2_level_vs_accuracy.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_budget()
    fig_levels()
    print("図を書き出した")
