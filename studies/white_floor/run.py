"""白色フロアの物理起源と測り方の表を作る。results/ の同名ファイルを上書きする。

実行: py -3.14 -B white_floor/run.py
すべて仮定したモデルでの計算で、実機データは含まない。
"""
import csv
import json
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar

import floor as f
import sources as src
from floor import Floor, LEGACY, POINTS, PLAN, T, UM, cs, est, ph

OUT = f.HERE / "results"
SEED = 20261229
REPS = 400000
TORR = 133.322368
PRIOR = json.loads((f.ROOT / "calibration_spec" / "results" / "summary.json").read_text(encoding="utf-8"))
LIMIT = {r["config"]: r for r in PRIOR["limits"] if r["hardware"] == "基準"}
IM_PURE = src.im_beta(1e-5)            # 損失正接 1e-5 の高純度ダイヤモンド（仮定）
IM_LOSSY = 1e-4                        # 不純物の多い場合の目安（仮定）
IM_SILICA = 0.1                        # シリカ球でよく使われる値（比較用）
DIPOLE = 100 * src.E_CHARGE * UM       # 永久双極子 100 e·μm（直径 5 μm のシリカ球の実測が 90〜190 e·μm）
# 気体の衝突率。1e-15 Pa は提案でよく置かれる値、あとの 2 つは反陽子の寿命から決めた上限（既報）
GAS = dict(cold=src.gas_rate(1e-15, 4.0), gabrielse=src.gas_rate(5e-17 * TORR, 4.2),
           base=src.gas_rate(2.7e-18 * 100, 6.2))
CONVENTION = 8 * np.pi / 3             # 飽和の率を λ_th²Λ と置く流儀（Romero-Isart 2011 など）との比
LOCAL4 = 2 * src.bb_absorb(4.0, IM_PURE) * (10 * UM) ** 2       # 4 K での吸収 + 放出（L = 10 μm）

SCENARIOS = {
    "仮置き（γ 0.020・c 0.005、L² 換算）": LEGACY,
    "冷たい装置（He 4 K・1e-15 Pa、周囲 4 K）": Floor(gas=GAS["cold"], local=LOCAL4, temp=4.0),
    "気体だけで γ 0.020（He 4 K・3.1e-15 Pa）": Floor(gas=0.020, local=LOCAL4, temp=4.0),
    "真空が Gabrielse (1990) の上限（5e-17 Torr）": Floor(gas=GAS["gabrielse"], local=LOCAL4, temp=4.0),
    "真空が BASE (2017) の上限（2.7e-18 mbar）": Floor(gas=GAS["base"], local=LOCAL4, temp=4.0),
    "周囲 8 K（気体 1e-15 Pa）": Floor(gas=GAS["cold"], local=2 * src.bb_absorb(8.0, IM_PURE) * (10 * UM) ** 2, temp=8.0),
    "共通の力が仮置きの c を作る（気体 1e-15 Pa）": Floor(gas=GAS["cold"], local=LOCAL4, common=0.0026, temp=4.0),
}


def save(name, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows


# ------------------------------------------------------------------ 0. 前回の表の再現
def reversal(L, sigma, env):
    """u(D, L; σ) + c_env(D, L) = 0 の最初の解（μm）。"""
    fn = lambda d: float(ph.rates(d, L, sigma)[1]) + env(d, L)
    return brentq(fn, L + 2 * ph.R + 0.5, 30.0, xtol=1e-13)


def movement(pp, cut, rho, floor_error=True, reps=200000):
    """log14 の Codex の表：共有校正の許容幅を半分に固定し、A と B の校正誤差の相関だけを変える。"""
    table = pp.make_map()
    na, ma, nb, mb = pp.PLANS[12]
    offset = ph.node(cs.B) - ph.node(cs.A)
    spec = PRIOR["recommended_sd"]
    common = {n: 0.5 * min(spec["A"][n], spec["B"][n]) for n in ("vib", "jitter", "white", "floor")}
    if not floor_error:
        common["floor"] = 0.0
    out = dict(rho=rho, floor_error=floor_error)
    for is_null in (True, False):
        rng = np.random.default_rng([SEED, 90, int(100 * rho), int(floor_error), int(is_null)])
        za = {n: rng.standard_normal((reps, 1)) for n in common}
        zb = {n: rho * za[n] + np.sqrt(1 - rho**2) * rng.standard_normal((reps, 1)) for n in common}
        sd = lambda key: {**{n: 0.5 * v for n, v in spec[key].items()}, **common}
        ea = cs.draw_errors("A", sd("A"), reps, rng, cs.BASE, za)
        eb = cs.draw_errors("B", sd("B"), reps, rng, cs.BASE, zb)
        fc = table(est.invert_scores(cs.scores("A", na, ma, *ea, reps=reps, seed=rng), cs.A, POINTS["A"][1]))
        zscore = cs.scores("B", nb, mb, *eb, reps=reps, seed=rng, shift=offset if is_null else 0.0)
        x = np.where(np.isfinite(fc[:, 0]), pp.contrast(fc, zscore), -np.inf)
        out["false_positive_pct" if is_null else "move_power_pct"] = 100 * float((x > cut).mean())
    return out


def reproduce():
    ref = {("A", 18.5): (0.83, -0.09), ("A", 21.0): (0.70, 1.47), ("B", 18.75): (1.63, -17.71), ("B", 21.0): (1.39, 1.78)}
    budget = []
    for key, (L, ds) in POINTS.items():
        c = cs.channels(ds, L)
        g, cf = f.rates(ds, L)
        for i, d in enumerate(ds):
            net = sum(cs.SIGN[k] * float(c[k][i]) for k in cs.CHANNELS)
            budget.append(dict(config=key, D_um=d, floor_c_e3=1e3 * float(cf[i]), log13_floor_c_e3=ref[key, d][0],
                               net_c_e3=1e3 * net, log13_net_c_e3=ref[key, d][1], floor_g_e3=1e3 * float(g[i])))
    floor_tol = []
    for i, (key, log13_tol, log13_in) in enumerate((("A", 24, 96.8), ("B", 25, 97.0))):
        up, dn = cs.tolerance(key, "floor", LIMIT[key]["bias_limit_um"])
        res = f.campaign(key, reps=REPS, seed=SEED + i)
        floor_tol.append(dict(config=key, tolerance_plus_pct=100 * up, tolerance_minus_pct=100 * dn,
                              log13_tolerance_pct=log13_tol, within_pct=100 * cs.within(res),
                              log13_within_pct=log13_in, sd_um=float(np.nanstd(res))))
    # log12 の反例（ChatGPT）と log14 の検算（Codex）
    model_a = lambda d, L: 5e-4
    model_b = lambda d, L: 1e-3 * (0.249694 + 0.042998 * (L / 5.5) ** 2 + 0.246430 * 2 ** (-(d - 20) / 10))
    # ログの係数は 6 桁に丸めてあるので、3 点が一致する係数を自分でも解き直す
    widths = (5.5, 7.75, 4.0)
    nodes = [reversal(L, 10.0, model_a) for L in widths]
    lhs = [[1.0, (L / 5.5) ** 2, 2 ** (-(d - 20) / 10)] for L, d in zip(widths, nodes)]
    coef = np.linalg.solve(lhs, [-1e3 * float(ph.rates(d, L, 9.995)[1]) for L, d in zip(widths, nodes)])
    solved = lambda d, L: 1e-3 * (coef[0] + coef[1] * (L / 5.5) ** 2 + coef[2] * 2 ** (-(d - 20) / 10))
    counter = []
    for L, da, log in zip(widths, nodes, (19.687298, 19.836712, 19.685857)):
        db = reversal(L, 9.995, model_b)
        counter.append(dict(L_um=L, model_A_um=da, model_B_um=db, difference_um=db - da, log12_um=log,
                            difference_solved_um=reversal(L, 9.995, solved) - da,
                            coefficients_solved=" ".join(f"{x:.6f}" for x in coef), coefficients_log12="0.249694 0.042998 0.246430"))
    pp = cs.load("pp_model", f.ROOT / "path_prediction" / "model.py")
    with (f.ROOT / "path_prediction" / "results" / "thresholds.csv").open(encoding="utf-8") as stream:
        cut = float(list(csv.DictReader(stream))[12]["critical"])
    log14 = {0.0: (5.19, 89.61), 0.5: (4.95, 90.00), 1.0: (4.65, 90.39)}
    move = []
    for rho, (fp, pw) in log14.items():
        move.append(dict(**movement(pp, cut, rho), log14_false_positive_pct=fp, log14_move_power_pct=pw))
    move.append(movement(pp, cut, 0.0, floor_error=False))
    save("reproduce_budget.csv", budget)
    save("reproduce_tolerance.csv", floor_tol)
    save("reproduce_counterexample.csv", counter)
    save("reproduce_movement.csv", move)
    return dict(budget=budget, floor_tolerance=floor_tol, counterexample=counter, movement=move)


# ------------------------------------------------------------------ 1. 物理起源ごとの大きさ
def origins():
    """仮置きの γ = 0.020 s⁻¹（L = 10 μm）を 1 つの起源だけで作るのに要る値。"""
    L, rate = 10 * UM, cs.FLOOR_G
    he, h2 = src.gas_pressure(rate, 4.0), src.gas_pressure(rate, 300.0, src.M_H2)
    rows = [
        dict(source="残留気体（He、4 K）", knob="圧力", value=he, unit="Pa", value_alt=he / TORR, unit_alt="Torr",
             L_power=0, correlation="なし（c = 0）",
             note=f"回折も数えると半分の {he / 2:.2e} Pa。飽和の率を λ_th²Λ と置く流儀なら {he / CONVENTION:.2e} Pa"),
        dict(source="残留気体（H₂、300 K の壁）", knob="圧力", value=h2, unit="Pa", value_alt=h2 / TORR, unit_alt="Torr",
             L_power=0, correlation="なし（c = 0）"),
        dict(source="迷光（1.55 μm）の散乱", knob="強度", value=src.stray_intensity(rate), unit="W/m²",
             value_alt=rate, unit_alt="光子/s", L_power=0, correlation="なし（c = 0）", note="散乱効率 2 と置いた目安"),
        dict(source="熱光子の散乱", knob="周囲温度", value=src.temp_for(rate, L, "scatter"), unit="K", L_power=2,
             correlation="正（D と温度で決まる）", note="率は T⁹"),
    ]
    for label, im in (("高純度（tan δ 1e-5）", IM_PURE), ("損失大（Im β 1e-4）", IM_LOSSY), ("シリカ相当（Im β 0.1）", IM_SILICA)):
        t = src.temp_for(rate, L, "absorb", im)
        rows.append(dict(source=f"熱放射の放出・{label}", knob="粒子の内部温度", value=t, unit="K", L_power=2,
                         correlation="なし（c = 0）", note=f"率は T⁶。放射だけで 300 K からここまで冷えるのに {src.cooling_time(300, t, im) / 86400:.2g} 日",
                         im_beta=im, cooling_days_from_300K=src.cooling_time(300, t, im) / 86400))
    rows += [
        dict(source="白色の共通加速度", knob="加速度 ASD", value=src.accel_asd(rate, L), unit="m/s²/√Hz",
             value_alt=src.accel_asd(rate, L) * src.MASS, unit_alt="N/√Hz", L_power=2, correlation="+1（c = γ）"),
        dict(source="残留電荷 1 e × 電場雑音", knob="電場 ASD", value=src.field_asd(rate, L), unit="V/m/√Hz", L_power=2,
             correlation="電荷の符号の積（±1）"),
        dict(source="永久双極子 100 e·μm × 電場勾配の雑音", knob="勾配 ASD", value=src.field_asd(rate, L, DIPOLE),
             unit="V/m²/√Hz", L_power=2, correlation="双極子の向きで −1〜+1"),
    ]
    # 仮置きの c = 0.005（L = D = 10 μm）を熱光子の散乱だけで作る温度
    t_c = brentq(lambda t: f.scatter10(t) * src.bb_coherence(10 * UM, t) - cs.FLOOR_C, 4.0, 20.0)
    extra = dict(temp_for_legacy_c_K=t_c, gamma_at_that_temp=f.scatter10(t_c),
                 c_ratio_D20_over_D10=src.bb_coherence(20 * UM, t_c) / src.bb_coherence(10 * UM, t_c),
                 legacy_c_ratio_D20_over_D10=0.5,
                 gas_wavelength_nm=dict(He_4K=1e9 * src.gas_wavelength(4.0), H2_300K=1e9 * src.gas_wavelength(300.0, src.M_H2)),
                 gas_saturation_length_nm=1e9 * src.gas_saturation_length(4.0),
                 gas_rate_at_1e15Pa=GAS["cold"], gas_rate_gabrielse=GAS["gabrielse"], gas_rate_base=GAS["base"],
                 convention_ratio=CONVENTION,
                 johnson_50ohm_4K_V=src.johnson_voltage(50, 4.0))
    # 双極子の例：1 cm 離れた 50 Ω・4 K の電極。電場は V/間隔、勾配は 電場/間隔 と置く
    gap = 1e-2
    e_n = src.johnson_voltage(50, 4.0) / gap
    extra["dipole_example"] = dict(gap_m=gap, field_asd=e_n, gradient_asd=e_n / gap,
                                   rate_A=src.charge_rate(5.5 * UM, DIPOLE, e_n / gap),
                                   rate_one_charge_A=src.charge_rate(5.5 * UM, src.E_CHARGE, e_n))
    coherence = [dict(temp_K=t, **{f"D_{d:g}um": src.bb_coherence(d * UM, t) for d in (10, 18.5, 21, 100, 1000)},
                      gamma_L10=f.scatter10(t)) for t in (4, 5, 6, 7, 8, 10)]
    return rows, coherence, extra


def scenario_budget():
    rows = []
    for name, fl in SCENARIOS.items():
        for key, (L, ds) in POINTS.items():
            g, c = f.rates(ds, L, fl)
            a = f.dp_self(L)
            for i, d in enumerate(ds):
                rows.append(dict(scenario=name, config=key, D_um=d, g_e3=1e3 * float(g[i]), c_e3=1e3 * float(c[i]),
                                 c_over_g=float(c[i] / g[i]), contrast_env=float(np.exp(-2 * T * g[i])),
                                 contrast_with_dp=float(np.exp(-2 * T * (g[i] + a)))))
    return rows


# ------------------------------------------------------------------ 2. σ に効く成分と、校正が要らなくなる水準
def sensitivity():
    rows, info = [], {}
    for key, (L, ds) in POINTS.items():
        limit, d = LIMIT[key]["bias_limit_um"], f.damp(L)
        for name, fl in (("気体 0.020 s⁻¹", Floor(gas=0.02)), ("放出・吸収 0.020 s⁻¹（L = 10 μm）", Floor(local=0.02)),
                         ("気体 0.042 s⁻¹", Floor(gas=GAS["gabrielse"]))):
            rows.append(dict(config=key, component=name, treatment="校正から丸ごと落とす", bias_um=f.bias(key, fl, Floor()),
                             limit_um=limit))
        slope = f.bias(key, Floor(common=1e-4 / d), Floor()) / 1e-4            # μm / s⁻¹（その配置での c）
        c_free = brentq(lambda c: abs(f.bias(key, Floor(common=c / d), Floor())) - limit, 1e-6, 5e-3)
        full = c_free / (1 - ph.FRACTION / 2)                                  # 保持中（枝が開ききった状態）の率
        # 温度が高いと零点を挟まなくなり推定不能（nan）になるので、格子で最初に超える所を探してから解く
        t_free = cs.solve(lambda t: f.bias(key, Floor(temp=t), Floor()), limit, 12.0)[0]
        legacy_c = f.rates(ds, L)[1]
        info[key] = dict(bias_per_c_um_s=slope, c_without_calibration=c_free, legacy_floor_c=[float(x) for x in legacy_c],
                         accel_asd=src.accel_asd(full, L * UM), force_asd=src.accel_asd(full, L * UM) * src.MASS,
                         field_asd_one_charge=src.field_asd(full, L * UM),
                         gradient_asd_dipole_100eum=src.field_asd(full, L * UM, DIPOLE),
                         ambient_temp_K=t_free)
        rows.append(dict(config=key, component="共通の力", treatment="校正から丸ごと落とす（予算を使い切る大きさ）",
                         c_per_s=c_free, bias_um=limit, limit_um=limit))
        for t in (4.0, 6.0, 7.0, 8.0):
            b = f.bias(key, Floor(temp=t), Floor())
            h = 1e-3
            slope_t = (f.bias(key, Floor(temp=t * (1 + h)), Floor()) - f.bias(key, Floor(temp=t * (1 - h)), Floor())) / (2 * h)
            c_t = f.rates(ds, L, Floor(temp=t))[1]
            rows.append(dict(config=key, component=f"熱光子の散乱（周囲 {t:g} K）", treatment="校正から丸ごと落とす",
                             c_per_s=float(c_t.mean()), bias_um=b, limit_um=limit,
                             thermometry_tolerance_pct=100 * limit / abs(slope_t)))
    return rows, info


# ------------------------------------------------------------------ 3. 物理フロアに差し替えたときの推定性能
def blind(fl):
    """校正のセンサーに見えるフロア。気体の衝突と粒子ごとの反跳は古典的な位相として読めないので落とす。"""
    return fl if fl.legacy else replace(fl, gas=0.0, local=0.0)


def performance():
    rows = []
    base = {}
    for j, (name, fl) in enumerate(SCENARIOS.items()):
        for i, key in enumerate("AB"):
            res = f.campaign(key, true=fl, cal=blind(fl), reps=REPS, seed=SEED + 100 + 10 * j + i)
            old = f.campaign(key, true=fl, reps=REPS, seed=SEED + 300 + 10 * j + i)
            sd = float(np.nanstd(res))
            base.setdefault(key, sd)
            sep = f.separability(key, fl)
            rows.append(dict(scenario=name, config=key, main_shots=PLAN[key][0], within_pct=100 * cs.within(res), sd_um=sd,
                             mean_bias_um=float(np.nanmean(res) - 10), shots_for_same_sd=PLAN[key][0] * (sd / base[key]) ** 2,
                             within_pct_if_sensor_saw_all=100 * cs.within(old),
                             separability_left=float(sep[0]), separability_right=float(sep[1])))
    return rows


def pressure_scan():
    """気体の衝突率を変えたときの σ の精度。校正は気体を見ない。"""
    rows = []
    levels = [("BASE の上限", GAS["base"]), ("5e-16 Pa", src.gas_rate(5e-16, 4.0)), ("1e-15 Pa", GAS["cold"]),
              ("2e-15 Pa", src.gas_rate(2e-15, 4.0)), ("3.1e-15 Pa", 0.020), ("Gabrielse の上限", GAS["gabrielse"])]
    for j, (name, gas) in enumerate(levels):
        fl = Floor(gas=gas, local=LOCAL4, temp=4.0)
        row = dict(level=name, gas_rate=gas, pressure_Pa_at_4K=src.gas_pressure(gas, 4.0))
        for i, key in enumerate("AB"):
            res = f.campaign(key, true=fl, cal=blind(fl), reps=REPS, seed=SEED + 500 + 10 * j + i)
            row.update({f"within_pct_{key}": 100 * cs.within(res), f"sd_um_{key}": float(np.nanstd(res)),
                        f"contrast_{key}": float(np.exp(-2 * T * gas))})
        rows.append(row)
    return rows


# ------------------------------------------------------------------ 4. 測り方と回数
def measure_gas():
    """単粒子・小さい幅での見え方。L に依らない率（気体・迷光）だけが残る。"""
    rows = []
    for label, gas in (("BASE の上限", GAS["base"]), ("1e-15 Pa", GAS["cold"]), ("3.1e-15 Pa", 0.020),
                       ("Gabrielse の上限", GAS["gabrielse"])):
        for Ls in (0.1, 0.3, 1.0):
            a = f.dp_self(Ls)
            other = (LOCAL4 + f.scatter10(4.0)) * f.damp(Ls)
            unit = float(f.single_sd(gas + a + other, 1.0))
            rows.append(dict(gas=label, gas_rate=gas, L_small_um=Ls, dp_self_rate=a, radiation_rate=other,
                             contamination_pct=100 * (a + other) / gas, visibility=float(np.exp(-T * (gas + a + other))),
                             shots_10pct=(unit / (0.10 * gas)) ** 2, shots_5pct=(unit / (0.05 * gas)) ** 2,
                             hours_10pct=(unit / (0.10 * gas)) ** 2 * T / 3600,
                             pressure_Pa=src.gas_pressure(gas, 4.0)))
    return rows


def measure_far():
    """遠方ペア（同じ 2 粒子を 1 mm 離す）で、D に依らない共通の相関率を読む回数。"""
    rows = []
    target = cs.DC_REF
    for name in ("冷たい装置（He 4 K・1e-15 Pa、周囲 4 K）", "気体だけで γ 0.020（He 4 K・3.1e-15 Pa）",
                 "共通の力が仮置きの c を作る（気体 1e-15 Pa）"):
        fl = SCENARIOS[name]
        for dp in (True, False):
            for Lp in (3.0, 4.0, 5.5, 7.75, 10.0, 14.0):
                p, m, c, u = f.far_pair(Lp, fl, dp=dp)
                unit = float(f.pair_sd(p, m, 1.0))
                need = target * (Lp / 5.5) ** 2                # A 配置（5.5 μm）で target になる精度
                rows.append(dict(scenario=name, dp_present=dp, L_far_um=Lp, D_far_um=1000.0, c_seen=c, newton_u=u,
                                 contrast=float(np.exp(-m)), shots=(unit / need) ** 2, days=(unit / need) ** 2 * T / 86400,
                                 shots_half_target=(2 * unit / need) ** 2))
    tail = [dict(D_um=d, newton_u_A=float(cs.newton_u(d, 5.5)), newton_u_B=float(cs.newton_u(d, 7.75)),
                 scatter_coherence_4K=src.bb_coherence(d * UM, 4.0)) for d in (100.0, 300.0, 600.0, 1000.0)]
    return rows, tail


def measure_amplified():
    """結合を既知の倍率で拡大して単粒子で読む（電荷 N 個で電場雑音を N² 倍にする）。"""
    rows = []
    for name, gas in (("1e-15 Pa", GAS["cold"]), ("3.1e-15 Pa", 0.020)):
        for L in (5.5, 7.75):
            base = gas + f.dp_self(L) + LOCAL4 * f.damp(L)
            cost = lambda x: (f.single_sd(base + x, 1.0) ** 2 + f.single_sd(base, 1.0) ** 2) / x**2
            best = minimize_scalar(cost, bounds=(1e-3, 2.0), method="bounded").x
            per = cost(best)
            rows.append(dict(gas=name, L_um=L, base_rate=base, best_added_rate=float(best),
                             shots_each_10pct=float(per / 0.10**2), shots_each_5pct=float(per / 0.05**2),
                             charges_if_one_charge_gives_budget=float(np.sqrt(best / cs.DC_REF))))
    return rows


def cooling():
    rows = []
    for label, im in (("高純度（tan δ 1e-5）", IM_PURE), ("損失大（Im β 1e-4）", IM_LOSSY), ("シリカ相当（Im β 0.1）", IM_SILICA)):
        for end in (20.0, 10.0, 6.0, 4.5):
            rate = src.bb_absorb(end, im) * (10 * UM) ** 2
            rows.append(dict(material=label, im_beta=im, internal_temp_K=end, emission_rate_L10=rate,
                             emission_rate_A=rate * f.damp(5.5), days_from_300K=src.cooling_time(300.0, end, im) / 86400))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    summary = dict(evidence="simulation_only_assumed_noise_model",
                   particle=dict(mass_kg=src.MASS, radius_um=src.RADIUS / UM, eps=src.EPS, beta=src.BETA),
                   assumed=dict(im_beta_pure=IM_PURE, im_beta_lossy=IM_LOSSY, im_beta_silica=IM_SILICA, dipole_e_um=100))
    summary["reproduce"] = reproduce()
    print("再現", summary["reproduce"]["floor_tolerance"], summary["reproduce"]["movement"])
    rows, coherence, extra = origins()
    save("origins.csv", rows)
    save("scatter_coherence.csv", coherence)
    summary["origins"], summary["origin_notes"] = rows, extra
    save("scenario_budget.csv", scenario_budget())
    sens, info = sensitivity()
    save("sensitivity.csv", sens)
    summary["no_calibration_levels"] = info
    perf = save("performance.csv", performance())
    summary["performance"] = perf
    summary["pressure_scan"] = save("pressure_scan.csv", pressure_scan())
    summary["measure_gas"] = save("measure_gas.csv", measure_gas())
    far, tail = measure_far()
    save("measure_far.csv", far)
    save("far_tail.csv", tail)
    summary["far_tail"] = tail
    summary["measure_amplified"] = save("measure_amplified.csv", measure_amplified())
    summary["cooling"] = save("cooling.csv", cooling())
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False,
                                                 default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())
                                      + "\n", encoding="utf-8")
    print("完了")


if __name__ == "__main__":
    main()
