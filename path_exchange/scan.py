"""経路交換 × カシミール項に強い配置の条件探索。results/ に CSV と summary.json を書く。

すべてシミュレーション。振動スペクトル、白色フロア、横ずれ雑音は仮定で、実機の校正値ではない。
実行: py -3.14 -B path_exchange/scan.py
"""
import csv
import json
from math import pi
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import model as m

OUT = Path(__file__).resolve().parent / "results"
PM = 1e-12
TARGET_C = 0.010          # 振動に割り当てる相関率（基準環境 0.015 のうち白色フロア 0.005 を除いた残り）
REF_FLOOR = m.Floor(0.030, 0.015)      # 旧資料の基準環境をすべて白色とみなした場合
BASE = m.Config()
SLOPES = (2.0, 3.0, 4.0, 6.0)
A_REF = 4e-10
# 交換の不完全さと横ずれの既定値（設計上の仮定）
EPS, JITTER = 1e-7, 1e-8
SLOW = dict(static=1e-9, drift=1e-9)
MARGIN = 1.5              # 耐性配置を選ぶときの、もつれ消失条件の余裕（基準配置は約 2.0）
_SEQ = {}


def seq(n, tau=0.0, mode="cross", kind="udd", **kw):
    key = (n, tau, mode, kind, tuple(sorted(kw.items())))
    if key not in _SEQ:
        _SEQ[key] = m.make_sequence(n, tau, mode, kind, **kw)
    return _SEQ[key]


def save(name, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows


def c_vib(s, vib, cfg=BASE):
    return m.vib_variance(s, vib, cfg) / (2 * s.T)


def udd_gap(n):
    return m.T_HOLD * np.sin(pi / (2 * n + 2)) ** 2


def conductor(d=BASE.d, width=BASE.L, name="導体球（タングステン密度）"):
    return m.Config(name, d=d, L=width, density=19250.0, metal=True)


# ------------------------------------------------------------------ 1. 交換回数と振動の残り
def slope_scan(n, tau, kind):
    """1 つの時刻表について、傾きごとの振動の相関率を返す（窓関数はすぐ手放す）。"""
    s = m.make_sequence(n, tau, "cross", kind)
    out = {slope: c_vib(s, m.Vibration(a_ref=A_REF, slope=slope)) for slope in SLOPES}
    s.release()
    return out


def vibration_table():
    rows = []
    cpmg = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    udd = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    for kind, ns in (("cpmg", cpmg), ("udd", udd)):
        for n in ns:
            for tau in (0.0, 1e-3):
                if tau and (n == 0 or (kind == "udd" and udd_gap(n) < tau) or (kind == "cpmg" and m.T_HOLD / n < tau)):
                    continue
                for slope, c in slope_scan(n, tau, kind).items():
                    rows.append(dict(slope=slope, kind=kind, n_exchange=n, tau_s=tau, c_vib_per_s=c))
    rows.sort(key=lambda r: (r["slope"], r["kind"], r["tau_s"], r["n_exchange"]))
    return save("vibration_vs_n.csv", rows)


def platform_table():
    """低周波の雑音レベルと高周波側の傾きごとに、必要な交換回数を探す。

    相関率は a_ref² に比例するので、時刻表ごとに 1 回だけ計算して換算する。
    """
    grids = dict(udd=list(range(2, 202, 2)),
                 cpmg=sorted(set(int(round(2 ** (k / 4))) for k in range(4, 49))))    # 2 ～ 4096
    table = {kind: {n: slope_scan(n, 0.0, kind) for n in grid} for kind, grid in grids.items()}
    zero = slope_scan(0, 0.0, "cpmg")
    rows = []
    for a_ref in (4e-10, 4e-12, 4e-14):
        scale = (a_ref / A_REF) ** 2
        for slope in SLOPES:
            vib = m.Vibration(a_ref=a_ref, slope=slope)
            need = m.white_equivalent_asd(TARGET_C)
            row = dict(a_ref=a_ref, slope=slope, c_no_exchange=zero[slope] * scale,
                       asd_meets_requirement_above_hz=brentq(lambda f: vib.asd(f) - need, 0.1, 1e6)
                       if vib.asd(0.1) > need else 0.1)
            for kind, grid in grids.items():
                n = next((k for k in grid if table[kind][k][slope] * scale <= TARGET_C), None)
                row[f"min_n_{kind}"] = n
                row[f"c_at_min_{kind}"] = table[kind][n][slope] * scale if n else None
                if kind == "udd" and n:
                    row["udd_shortest_interval_ms"] = udd_gap(n) * 1e3
            rows.append(row)
    return save("platform.csv", rows)


# ------------------------------------------------------------------ 2. 交換方式の比較と落とし穴
def mode_table(n=64, slope=4.0):
    vib = m.Vibration(slope=slope)
    cases = [("すれ違い・瞬時", dict(tau=0.0, mode="cross")),
             ("すれ違い 1 ms", dict(tau=1e-3, mode="cross")),
             ("すれ違い 2 ms", dict(tau=2e-3, mode="cross")),
             ("回転・同じ向き 0.1 ms", dict(tau=1e-4, mode="rotate")),
             ("回転・同じ向き 1 ms", dict(tau=1e-3, mode="rotate")),
             ("回転・1 回転ごとに逆回転 1 ms", dict(tau=1e-3, mode="rotate", turns="windunwind")),
             ("回転・1 回転ごとに逆回転 2 ms", dict(tau=2e-3, mode="rotate", turns="windunwind")),
             ("すれ違い 1 ms＋開閉 0.5 ms（時刻そのまま）", dict(tau=1e-3, mode="cross", edge=True))]
    rows = []

    def add(name, s):
        r = m.evaluate(s, BASE, vib)
        rows.append(dict(case=name, c_vib_per_s=r["c_vib"], dp_a_mean=r["dp_a_mean"], dp_u_mean=r["dp_u_mean"],
                         yy_dp_no_env=r["yy_dp_no_env"], yy_dp=r["yy_dp"], pass_probability=r["pass_probability"],
                         power=r["power"]))
        s.release()

    for name, kw in cases:
        add(name, m.make_sequence(n, kind="udd", **kw))
    # 開閉の面積の不足ぶんだけ時刻表を内側に寄せ直す
    tau = 1e-3
    x = tau * (0.5 - 1 / pi)
    add("すれ違い 1 ms＋開閉 0.5 ms（時刻を寄せ直す）",
        m.make_sequence(n, tau, "cross", "udd", edge=True, centers=x + m.udd_times(n, m.T_HOLD - 2 * x)))
    return save("modes.csv", rows)


def passband_table():
    """感度がどの周波数帯に移るか。窓関数の面積の 1% と 50% に達する周波数。"""
    rows = []
    for kind, n in (("cpmg", 0), ("cpmg", 64), ("cpmg", 1024), ("udd", 18), ("udd", 56), ("udd", 64), ("udd", 96)):
        s = m.make_sequence(n, 0.0, "cross", kind)
        f1, f50 = m.window_quantiles(s)
        rows.append(dict(sequence=s.label, f_1pct_hz=f1, f_50pct_hz=f50))
        s.release()
    return save("passband.csv", rows)


# ------------------------------------------------------------------ 3. 交換の不完全さ
def imperfection_table(n=64, tau=1e-3, slope=4.0):
    vib = m.Vibration(slope=slope)
    base = c_vib(seq(n, tau), vib)
    rows = []
    for eps in (0.0, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5):
        s = seq(n, tau, eps=eps)
        phase = m.offset_variance(s, m.Offsets(static=1e-9), BASE) ** 0.5
        rows.append(dict(kind="asymmetry", value=eps, c_vib_per_s=c_vib(s, vib), static_1nm_phase_rad=phase))
        s.release()
    for jit in (0.0, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6):
        s = seq(n, tau, jitter=jit)
        rows.append(dict(kind="timing_jitter_s", value=jit, c_vib_per_s=c_vib(s, vib)))
        s.release()
    save("imperfection.csv", rows)
    extra = 0.001
    eps_tol = 1e-6 * (extra / (c_vib(seq(n, tau, eps=1e-6), vib) - base)) ** 0.5
    jit_tol = 1e-7 * (extra / (c_vib(seq(n, tau, jitter=1e-7), vib) - base)) ** 0.5
    return dict(c_vib_ideal=base, asymmetry_for_plus_0p001=eps_tol, jitter_s_for_plus_0p001=jit_tol,
                separation_mismatch_m=eps_tol * BASE.L)


# ------------------------------------------------------------------ 4. カシミール項と横ずれ
def tolerance(fn, hi, target=0.90):
    """fn(x) = 検出力 が target を下回る最初の x。最初から届かなければ None。"""
    if fn(0.0) < target:
        return None
    if fn(hi) >= target:
        return hi
    return brentq(lambda x: fn(x) - target, 0.0, hi, xtol=hi * 1e-7)


def white_tolerance(s, cfg, vib, floor=m.Floor()):
    """総合検出力 90% を保てる相対位置の白色雑音の上限（m/√Hz）。静的ずれとドリフトは既定値。"""
    return tolerance(lambda x: m.evaluate(s, cfg, vib, m.Offsets(white=x, **SLOW), floor, shots=False)["power"], 50 * PM)


def offset_table(s_ex, vib):
    rows = []
    none = seq(0, 0.0, "cross", "cpmg")
    for pm in (0.0, 0.05, 0.10, 0.15, 0.20):
        r = m.evaluate(none, BASE, None, m.Offsets(static=pm * PM), REF_FLOOR)
        rows.append(dict(case="交換なし（旧資料の基準環境）", static_pm=pm, drift_pm_per_s=0, white_pm_rtHz=0,
                         yy_dp=r["yy_dp"], power=r["power"], shots_for_90=r["shots_for_90"]))
    for st, dr, wh in ((0, 0, 0), (0.2, 0, 0), (1e3, 0, 0), (1e5, 0, 0), (0, 1, 0), (0, 1e3, 0),
                       (0, 0, 0.05), (0, 0, 0.1), (0, 0, 0.2), (0, 0, 0.3), (0, 0, 0.4), (0, 0, 0.5), (1e3, 1e3, 0.1)):
        r = m.evaluate(s_ex, BASE, vib, m.Offsets(st * PM, dr * PM, wh * PM))
        rows.append(dict(case=f"交換あり {s_ex.label}", static_pm=st, drift_pm_per_s=dr, white_pm_rtHz=wh,
                         gamma_off=r["gamma_off"], yy_dp=r["yy_dp"], power=r["power"],
                         shots_for_90=r["shots_for_90"]))
    return save("offset.csv", rows)


def geometry_grid(s_ex, vib):
    """距離 d と重ね合わせ幅 L の格子（ダイヤモンド球）。導体球の許容値は κ の比で換算できる。"""
    ratio = BASE.kappa() / conductor().kappa()
    rows = []
    for d in np.arange(7.0, 13.01, 0.25):
        for width in np.arange(7.0, 12.01, 0.25):
            cfg = m.Config("grid", d=d * 1e-6, L=width * 1e-6)
            r = m.evaluate(s_ex, cfg, vib, m.Offsets(**SLOW))
            tol = white_tolerance(s_ex, cfg, vib)
            rows.append(dict(d_um=d, L_um=width, kappa_rad_per_s_pm=cfg.kappa() * PM, dp_a=cfg.a, dp_u=cfg.u,
                             c_env=r["c_env"], yy_dp=r["yy_dp"], power=r["power"], shots_for_90=r["shots_for_90"],
                             entanglement_free=r["entanglement_free"], separability_margin=r["separability_margin"],
                             white_tol_diamond_pm_rtHz=0.0 if tol is None else tol / PM,
                             white_tol_conductor_pm_rtHz=0.0 if tol is None else tol * ratio / PM))
    save("config_grid.csv", rows)
    # もつれ消失の十分条件 sinh(M/2)·sinh(P/2) ≥ 1 を余裕 MARGIN で満たす配置のうち、許容雑音が最大の点
    ok = [r for r in rows if r["separability_margin"] >= MARGIN]
    best = max(ok, key=lambda r: r["white_tol_diamond_pm_rtHz"])
    return rows, (best["d_um"] * 1e-6, best["L_um"] * 1e-6)


def config_row(cfg, s_ex, vib):
    none = seq(0, 0.0, "cross", "cpmg")
    r = m.evaluate(s_ex, cfg, vib, m.Offsets(**SLOW))
    white = white_tolerance(s_ex, cfg, vib)
    static = tolerance(lambda x: m.evaluate(none, cfg, None, m.Offsets(static=x), shots=False)["power"], 50 * PM)
    return dict(config=cfg.name, d_um=round(cfg.d * 1e6, 6), L_um=round(cfg.L * 1e6, 6), radius_um=cfg.radius * 1e6,
                kappa_rad_per_s_pm=cfg.kappa() * PM, cp_zz_rad_per_s=cfg.cp_zz, dp_a=cfg.a, dp_u=cfg.u,
                yy_dp_no_env=r["yy_dp_no_env"], c_env=r["c_env"], yy_dp=r["yy_dp"], power=r["power"],
                shots_for_90=r["shots_for_90"], entanglement_free=r["entanglement_free"],
                separability_margin=r["separability_margin"],
                white_offset_tol_pm_rtHz=None if white is None else white / PM,
                static_tol_no_exchange_pm=None if static is None else static / PM)


def config_table(s_ex, vib, robust):
    d, width = robust
    cfgs = [BASE, conductor(), m.Config("シリカ球", density=2200.0, eps_r=3.8),
            m.Config("距離 9 μm", d=9e-6), m.Config("距離 12 μm", d=12e-6),
            m.Config("重ね合わせ幅 8 μm", L=8e-6), m.Config("重ね合わせ幅 12 μm", L=12e-6),
            m.Config("耐性配置（ダイヤモンド球）", d=d, L=width),
            conductor(d, width, "耐性配置（導体球）")]
    return save("configs.csv", (config_row(c, s_ex, vib) for c in cfgs))


# ------------------------------------------------------------------ 5. 条件探索
def feasibility_table(robust):
    d, width = robust
    cfgs = [BASE, m.Config("耐性配置（ダイヤモンド球）", d=d, L=width), conductor(d, width, "耐性配置（導体球）")]
    rows = []
    for slope in (3.0, 4.0, 6.0):
        for a_white in (0.0, 1e-16, 2e-16):
            vib = m.Vibration(slope=slope, a_white=a_white)
            for n in (8, 16, 24, 32, 48, 64, 96):
                s = seq(n, 1e-3, "cross", "udd", eps=EPS, jitter=JITTER)
                for cfg in cfgs:
                    for wh in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
                        for floor_name, floor in (("割当 (0.020, 0.005)", m.Floor()), ("基準全量 (0.030, 0.015)", REF_FLOOR)):
                            r = m.evaluate(s, cfg, vib, m.Offsets(white=wh * PM, **SLOW), floor)
                            rows.append(dict(slope=slope, a_white=a_white, n_exchange=n, config=cfg.name,
                                             white_offset_pm_rtHz=wh, floor=floor_name, c_vib=r["c_vib"],
                                             gamma_env=r["gamma_env"], c_env=r["c_env"], yy_env=r["yy_env"],
                                             yy_dp=r["yy_dp"], pass_probability=r["pass_probability"],
                                             power=r["power"], shots_for_90=r["shots_for_90"],
                                             entanglement_free=r["entanglement_free"],
                                             feasible=bool(r["c_env"] <= m.RATE_CAP and r["power"] >= 0.90)))
                s.release()
    return save("feasible.csv", rows)


def candidate_table(robust):
    """最終候補。交換の不完全さ・静的ずれ・ドリフトは既定値を入れる。"""
    d, width = robust
    s = seq(64, 1e-3, "cross", "udd", eps=EPS, jitter=JITTER)
    vib = m.Vibration(slope=4.0)
    cases = [("A 基準配置", BASE, 0.1, m.Floor()),
             ("B 耐性配置（ダイヤモンド球）", m.Config("耐性配置", d=d, L=width), 0.2, m.Floor()),
             ("C 耐性配置（導体球）", conductor(d, width, "耐性配置（導体球）"), 1.0, m.Floor()),
             ("参考: 基準配置・白色フロアを基準全量に", BASE, 0.1, REF_FLOOR),
             ("参考: 基準配置・横ずれ雑音 0.3 pm/√Hz", BASE, 0.3, m.Floor())]
    rows = []
    for name, cfg, wh, floor in cases:
        r = m.evaluate(s, cfg, vib, m.Offsets(white=wh * PM, **SLOW), floor)
        tol = white_tolerance(s, cfg, vib, floor)
        rows.append(dict(case=name, d_um=round(cfg.d * 1e6, 6), L_um=round(cfg.L * 1e6, 6), white_offset_pm_rtHz=wh,
                         floor_gamma=floor.gamma, floor_c=floor.c, c_vib=r["c_vib"], gamma_off=r["gamma_off"],
                         gamma_env=r["gamma_env"], c_env=r["c_env"], sum_variance_rad2=r["sum_variance_rad2"],
                         yy_env=r["yy_env"], yy_env_max=r["yy_env_max"], yy_dp=r["yy_dp"], gap=r["gap"],
                         pass_probability=r["pass_probability"], signal_power=r["signal_power"], power=r["power"],
                         shots_for_90=r["shots_for_90"], entanglement_free=r["entanglement_free"],
                         white_tol_pm_rtHz=None if tol is None else tol / PM))
    return save("candidates.csv", rows)


def main():
    OUT.mkdir(exist_ok=True)
    vib4 = m.Vibration(slope=4.0)
    s_ex = seq(64, 1e-3, "cross", "udd", eps=EPS, jitter=JITTER)
    vibration_table()
    platform = platform_table()
    modes = mode_table()
    passband = passband_table()
    imperfect = imperfection_table()
    offsets = offset_table(seq(64, 1e-3, "cross", "udd"), vib4)
    grid, robust = geometry_grid(s_ex, vib4)
    configs = config_table(s_ex, vib4, robust)
    candidates = candidate_table(robust)
    feasible = feasibility_table(robust)
    none = m.evaluate(seq(0, 0.0, "cross", "cpmg"), BASE, vib4)
    limit = m.calibration_limit()
    summary = dict(
        evidence="simulation_only_assumed_noise_spectra",
        constants=dict(mass_kg=m.MASS, sigma_m=m.SIGMA, T_s=m.T_HOLD, bound_per_s=m.RATE_CAP,
                       dp_a=BASE.a, dp_u=BASE.u, coupling_rad_s_per_m=BASE.coupling,
                       kappa_rad_per_s_pm=BASE.kappa() * PM, cp_zz_rad_per_s=BASE.cp_zz,
                       sphere_radius_um=BASE.radius * 1e6),
        defaults=dict(asymmetry=EPS, timing_jitter_s=JITTER, static_offset_m=SLOW["static"],
                      drift_m_per_s=SLOW["drift"], floor_gamma=m.Floor().gamma, floor_c=m.Floor().c,
                      vibration="4e-10 m/s²/√Hz at 0.1 Hz, ASD ∝ f⁻⁴ above"),
        white_asd_for_c_0p010=m.white_equivalent_asd(TARGET_C),
        white_asd_for_c_0p030=m.white_equivalent_asd(m.RATE_CAP),
        calibration=dict(max_sample_variance_rad2=limit,
                         max_gamma_plus_c_for_95pct_pass=next(
                             x for x in np.arange(0.060, 0.030, -0.0001) if m.pass_probability(20 * x) >= 0.95)),
        no_exchange=dict(c_vib=none["c_vib"], needed_power_suppression=none["c_vib"] / TARGET_C),
        platform=platform, modes=modes, passband=passband, imperfection=imperfect,
        robust_geometry_um=dict(d=round(robust[0] * 1e6, 6), L=round(robust[1] * 1e6, 6), separability_margin_required=MARGIN),
        configs=configs, candidates=candidates,
        feasible_count=sum(r["feasible"] for r in feasible), feasible_total=len(feasible),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n",
                                      encoding="utf-8")
    for name, rows in (("platform", platform), ("modes", modes), ("passband", passband), ("offsets", offsets),
                       ("configs", configs), ("candidates", candidates)):
        print("==", name)
        for row in rows:
            print({k: (float(f"{v:.5g}") if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
    print("imperfection", imperfect)
    print("robust", robust, "calibration", summary["calibration"], "feasible", summary["feasible_count"], "/", summary["feasible_total"])


if __name__ == "__main__":
    main()
