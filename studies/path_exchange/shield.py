"""導体シールド板を粒子の中間に置いた場合の感度の換算。results/shield.csv を書く。

粒子どうしの CP 相互作用が板で完全に遮られると仮定し、代わりに現れる粒子–板の
遅延カシミール・ポルダー相互作用 V(z) = −3ħcα/(8π z⁴)（完全導体の平面、点双極子近似）だけを見る。
板の熱振動、パッチ電位、板の厚みや有限の導電率は入れていない。換算であって雑音予測ではない。
実行: py -3.14 -B path_exchange/shield.py   （先に scan.py を実行しておく）
"""
import csv
import json
from math import pi, sqrt
from pathlib import Path

from scipy.constants import c as C_LIGHT

import model as m

OUT = Path(__file__).resolve().parent / "results"
PM = 1e-12


def wall(cfg, z):
    """粒子–板の位相周波数 V/ħ とその 1 階・2 階微分（rad/s, rad/s/m, rad/s/m²）。"""
    alpha = cfg.radius**3 * (1.0 if cfg.metal else (cfg.eps_r - 1) / (cfg.eps_r + 2))
    v = 3 * C_LIGHT * alpha / (8 * pi * z**4)
    return v, 4 * v / z, 20 * v / z**2


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for cand in summary["candidates"][:2]:
        cfg = m.Config("x", d=cand["d_um"] * 1e-6, L=cand["L_um"] * 1e-6)
        z = cfg.d / 2
        v, dv, ddv = wall(cfg, z)
        k_tilt = 2 * dv * cfg.L                      # 板の傾き 1 rad あたりの 01–10 位相周波数
        tol_offset = cand["white_tol_pm_rtHz"] * PM  # シールドなしで許容できる相対位置雑音
        tilt_tol = tol_offset * cfg.kappa() / k_tilt
        static_tilt = 1e-6
        k_plate = 2 * ddv * static_tilt * cfg.L      # 静的な傾き 1 μrad のとき、板の変位 1 m あたりの同符号位相
        plate_tol = 2 * sqrt(0.003) / k_plate        # 同符号の相関率を 0.003 s⁻¹ に抑える板の変位雑音
        rows.append(dict(case=cand["case"], d_um=cand["d_um"], L_um=cand["L_um"], plate_distance_um=z * 1e6,
                         wall_phase_rad_per_s=v, kappa_pair_rad_per_s_pm=cfg.kappa() * PM,
                         kappa_tilt_rad_per_s_prad=k_tilt * 1e-12,
                         white_offset_tol_no_shield_pm_rtHz=cand["white_tol_pm_rtHz"],
                         white_tilt_tol_with_shield_prad_rtHz=tilt_tol * 1e12,
                         plate_displacement_tol_pm_rtHz_at_1urad=plate_tol / PM))
    with (OUT / "shield.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
