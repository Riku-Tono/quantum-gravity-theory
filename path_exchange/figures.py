"""results/ の CSV とモデルから図を作る。すべてシミュレーションで、実機データは含まない。

実行: py -3.14 -B path_exchange/figures.py   （先に scan.py を実行しておく）
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq

import model as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SLOPE_COLOR = {2.0: BLUE, 4.0: ORANGE, 6.0: AQUA}
SLOPE_NAME = {2.0: "f$^{-2}$ で低下", 4.0: "f$^{-4}$ で低下", 6.0: "f$^{-6}$ で低下"}
SEQ_BLUE = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
PM = 1e-12

installed = {f.name for f in font_manager.fontManager.ttflist}
JP = next((n for n in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP") if n in installed), None)
plt.rcParams.update({"font.family": [JP or "sans-serif"], "font.size": 10, "axes.unicode_minus": False,
                     "mathtext.default": "regular", "savefig.facecolor": "white"})


def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


SUMMARY = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))


def style(ax, grid="both"):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.grid(True, axis=grid, which="major", color=GRID, linewidth=0.8)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def titles(fig, title, subtitle, y=0.975):
    fig.text(0.06, y, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.06, y - 0.055, subtitle, fontsize=9.5, color=INK2, ha="left", va="top")


def reference(ax, y, text, x=None, va="bottom", ha="right"):
    ax.axhline(y, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
    x = ax.get_xlim()[1 if ha == "right" else 0] if x is None else x
    ax.annotate(text, (x, y), xytext=(-4 if ha == "right" else 4, 4 if va == "bottom" else -4),
                textcoords="offset points", ha=ha, va=va, fontsize=9, color=INK2)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ 図 1
def fig_vibration():
    rows = [r for r in read("vibration_vs_n.csv") if float(r["tau_s"]) == 0.0 and float(r["slope"]) in SLOPE_COLOR]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.78, bottom=0.19, wspace=0.07)
    titles(fig, "経路交換の回数と、振動が作る環境相関率の残り",
           "装置の加速度雑音は 0.1 Hz で 4×10$^{-10}$ m/s²/√Hz、それより上の下がり方を 3 通りに仮定。保持 5 秒、瞬時交換。\n"
           "交換なしは 5×10$^{10}$ s$^{-1}$。10$^{-6}$ s$^{-1}$ 未満は数値精度の外なので描いていない。")
    floor = 1e-6
    for ax, kind, name in zip(axes, ("cpmg", "udd"), ("等間隔（CPMG）", "Uhrig の時刻（UDD）")):
        style(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for slope, color in SLOPE_COLOR.items():
            pts = sorted((int(r["n_exchange"]), float(r["c_vib_per_s"])) for r in rows
                         if r["kind"] == kind and float(r["slope"]) == slope and int(r["n_exchange"]) > 0)
            x = np.array([p[0] for p in pts], float)
            y = np.array([p[1] for p in pts])
            keep = y >= floor
            ax.plot(x[keep], y[keep], color=color, linewidth=2, marker="o", markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1.2, label=SLOPE_NAME[slope], zorder=3)
        ax.set_xlim(0.8, 6000)
        ax.set_ylim(floor, 1e11)
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1,000"])
        ax.set_yticks([10.0**k for k in range(-6, 12, 2)])
        ax.set_xlabel("保持 5 秒のあいだの経路交換の回数")
        ax.set_title(name, fontsize=10.5, color=INK, loc="left", pad=6)
        reference(ax, 0.010, "振動の割当 0.010 s$^{-1}$", va="top", ha="left")
    axes[0].set_ylabel("振動による環境相関率 c（s$^{-1}$）")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5,
               labelcolor=INK2, bbox_to_anchor=(0.53, 0.01), title="0.1 Hz より上の加速度雑音", title_fontsize=9.5)
    save(fig, "fig1_vibration_vs_exchanges.png")


# ------------------------------------------------------------------ 図 2
def fig_spectrum():
    need = m.white_equivalent_asd(0.010)
    f = np.logspace(-2, 3, 600)
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fig.subplots_adjust(left=0.115, right=0.96, top=0.78, bottom=0.12)
    titles(fig, "交換で感度を移した先の周波数で、装置の加速度雑音が必要水準を下回るか",
           "経路交換は白色雑音を減らせない。必要水準より上にある周波数帯から感度を外すことしかできない。\n"
           "丸印は、仮定した装置雑音が必要水準まで下がる周波数。")
    style(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    place = {2.0: ((-7, -15), "right"), 4.0: ((9, 7), "left"), 6.0: ((-9, -15), "right")}
    for slope, color in SLOPE_COLOR.items():
        vib = m.Vibration(slope=slope)
        ax.plot(f, vib.asd(f), color=color, linewidth=2, zorder=3, label=SLOPE_NAME[slope])
        cross = brentq(lambda x: vib.asd(x) - need, 0.1, 1e4)
        if cross <= f[-1]:
            ax.plot([cross], [need], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=4)
            ax.annotate(f"{cross:.3g} Hz", (cross, need), xytext=place[slope][0], textcoords="offset points",
                        ha=place[slope][1], fontsize=9, color=INK)
    ax.set_xlim(0.01, 1000)
    ax.set_ylim(1e-19, 1e-8)
    ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1,000"])
    ax.set_yticks([10.0**k for k in range(-19, -7, 2)])
    reference(ax, need, f"必要水準 {need * 1e16:.1f}" + "×10$^{-16}$（c = 0.010 s$^{-1}$）", ha="left", va="top")
    reference(ax, 1.74e-15, "LISA Pathfinder 1.74×10$^{-15}$（宇宙）", ha="left")
    ax.annotate("引用値 4×10$^{-10}$（0.1 Hz、地上防振）", (0.1, 4e-10), xytext=(0.25, 3e-9), fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1))
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK2, title="0.1 Hz より上の下がり方",
              title_fontsize=9.5)
    ax.set_xlabel("周波数（Hz）")
    ax.set_ylabel("加速度雑音の振幅スペクトル密度（m/s²/√Hz）")
    save(fig, "fig2_required_acceleration_noise.png")


# ------------------------------------------------------------------ 図 3
def envelope_of(f, w, bins):
    idx = np.digitize(f, bins)
    out = np.full(len(bins) - 1, np.nan)
    for k in range(1, len(bins)):
        sel = w[idx == k]
        if sel.size:
            out[k - 1] = sel.max()
    return np.sqrt(bins[:-1] * bins[1:]), out


def fig_filter():
    bins = np.logspace(-2, 3, 150)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    fig.subplots_adjust(left=0.115, right=0.84, top=0.78, bottom=0.12)
    titles(fig, "経路交換は、振動への感度を低周波から高周波へ移す",
           "交換の時刻表をフーリエ変換した窓関数の包絡線。交換 64 回、保持 5 秒。曲線の下の面積（白色雑音への感度）は 3 本とも同じ。\n"
           "破線は、f$^{-4}$ で下がる装置雑音を 0.010 s$^{-1}$ に収めるのに要る低周波側の抑圧。")
    style(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    cases = (("交換なし", m.make_sequence(0), BLUE), ("CPMG-64", m.make_sequence(64, 0.0, "cross", "cpmg"), ORANGE),
             ("UDD-64", m.make_sequence(64, 0.0, "cross", "udd"), AQUA))
    for name, s, color in cases:
        f, w = s.window()
        x, y = envelope_of(f[1:], w[1:] / s.T**2, bins)
        ok = np.isfinite(y) & (y > 1e-17)
        ax.plot(x[ok], y[ok], color=color, linewidth=2, label=name, zorder=3)
        s.release()
    ax.set_xlim(0.01, 1000)
    ax.set_ylim(1e-17, 3)
    ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1,000"])
    ax.set_yticks([10.0**k for k in range(-16, 1, 4)])
    need = 1 / SUMMARY["no_exchange"]["needed_power_suppression"]
    mant, expo = f"{need:.1e}".split("e")
    reference(ax, need, f"必要な抑圧 {mant}×10$^{{{int(expo)}}}$", va="top")
    ax.set_xlabel("振動の周波数（Hz）")
    ax.set_ylabel("感度（交換なしの直流を 1 とする）")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9.5, labelcolor=INK2)
    save(fig, "fig3_sensitivity_window.png")


# ------------------------------------------------------------------ 図 4
def fig_offsets():
    robust = SUMMARY["robust_geometry_um"]
    d, width = robust["d"] * 1e-6, robust["L"] * 1e-6
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.76, bottom=0.25, wspace=0.07)
    titles(fig, "カシミール項：静的な横ずれは交換で消え、残るのは相対位置の速い揺れだけ",
           "総合検出力（校正合格 × 2,200 試行で 1,394 一致以上）。左は前回の資料と同じ条件。\n"
           "右は UDD-64・すれ違い 1 ms で、静的なずれ 1 nm とドリフト 1 nm/s を入れたまま白色雑音を変えた。")
    none = m.make_sequence(0)
    ref = m.Floor(0.030, 0.015)
    ax = axes[0]
    style(ax)
    x = np.linspace(0, 0.25, 101)
    y = [m.evaluate(none, off=m.Offsets(static=v * PM), floor=ref, shots=False)["power"] * 100 for v in x]
    ax.plot(x, y, color=BLUE, linewidth=2, zorder=3)
    ax.set_xlim(0, 0.25)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(0, 100)
    ax.set_xlabel("試行ごとの静的な相対横ずれの標準偏差（pm）")
    ax.set_ylabel("総合検出力（%）")
    ax.set_title("交換なし：静的なずれ 0.1 pm で 76% に低下", fontsize=10.5, color=INK, loc="left", pad=6)
    reference(ax, 90, "目標 90%")
    ax = axes[1]
    style(ax)
    s = m.make_sequence(64, 1e-3, "cross", "udd", eps=1e-7, jitter=1e-8)
    vib = m.Vibration(slope=4.0)
    x = np.linspace(0, 3.0, 121)
    um = "$\\mathrm{\\mu m}$"
    cases = ((f"基準配置（d = 10 {um}, L = 10 {um}）", m.Config(), BLUE),
             (f"耐性配置（d = {robust['d']:g} {um}, L = {robust['L']:g} {um}）", m.Config("r", d=d, L=width), ORANGE),
             ("耐性配置 + 導体球", m.Config("c", d=d, L=width, density=19250.0, metal=True), AQUA))
    for name, cfg, color in cases:
        y = [m.evaluate(s, cfg, vib, m.Offsets(static=1e-9, drift=1e-9, white=v * PM), shots=False)["power"] * 100
             for v in x]
        ax.plot(x, y, color=color, linewidth=2, label=name, zorder=3)
    ax.set_xlim(0, 3.0)
    ax.set_xlabel("相対位置の白色雑音（pm/√Hz）")
    ax.set_title("交換あり：静的なずれ 1 nm でも低下しない", fontsize=10.5, color=INK, loc="left", pad=6)
    reference(ax, 90, "目標 90%")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5, labelcolor=INK2,
               bbox_to_anchor=(0.53, 0.01))
    save(fig, "fig4_casimir_offsets.png")


# ------------------------------------------------------------------ 図 5
def fig_geometry():
    rows = read("config_grid.csv")
    robust = SUMMARY["robust_geometry_um"]
    d = sorted({float(r["d_um"]) for r in rows})
    width = sorted({float(r["L_um"]) for r in rows})
    tol = np.full((len(width), len(d)), np.nan)
    margin = np.full_like(tol, np.nan)
    for r in rows:
        i, j = width.index(float(r["L_um"])), d.index(float(r["d_um"]))
        tol[i, j] = float(r["white_tol_diamond_pm_rtHz"])
        margin[i, j] = float(r["separability_margin"])
    fig, ax = plt.subplots(figsize=(8.0, 5.9))
    fig.subplots_adjust(left=0.1, right=0.93, top=0.76, bottom=0.11)
    titles(fig, "カシミール項に強い配置：検出力 90% を保てる相対位置雑音の上限",
           "ダイヤモンド球、UDD-64・すれ違い 1 ms、保持 5 秒、2,200 試行。いちばん薄い色は雑音ゼロでも 90% に届かない配置。\n"
           "黒線より下では 5 秒の時点で DP のもつれが残る（消失後の相関という前提から外れる）。")
    ax.set_facecolor("white")
    mesh = ax.pcolormesh(d, width, tol, cmap=SEQ_BLUE, vmin=0, vmax=np.nanmax(tol), shading="nearest")
    ax.contour(d, width, margin, levels=[1.0], colors=[INK], linewidths=1.5)
    for (x, y), text, offset in (((10, 10), "基準配置", (9, 7)), ((robust["d"], robust["L"]), "耐性配置", (9, -14))):
        ax.plot([x], [y], "o", color="white", markersize=9, markeredgecolor=INK, markeredgewidth=1.5, zorder=4)
        value = tol[int(np.argmin(np.abs(np.array(width) - y))), int(np.argmin(np.abs(np.array(d) - x)))]
        ax.annotate(f"{text} {value:.2f}", (x, y), xytext=offset, textcoords="offset points", fontsize=9.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_xlabel("粒子間距離 d（$\\mathrm{\\mu m}$）", color=INK2)
    ax.set_ylabel("重ね合わせ幅 L（$\\mathrm{\\mu m}$）", color=INK2)
    bar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.045)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK2, labelsize=9, length=0)
    bar.set_label("許容できる白色の相対位置雑音（pm/√Hz）", color=INK2)
    save(fig, "fig5_geometry_tolerance.png")


if __name__ == "__main__":
    fig_vibration()
    fig_spectrum()
    fig_filter()
    fig_offsets()
    fig_geometry()
