"""sources.py と floor.py とは別の経路での検算。results/checks.json を書く。

実行: py -3.14 -B white_floor/verify.py
1. 熱放射の閉じた式を、光子流 × 断面積 × 反跳の数値積分で確かめる
2. 散乱の 2 粒子間の相関係数を、光子を 1 個ずつ引く乱数計算で確かめる
3. 気体の衝突を 1 個ずつ引き、反跳の大きさと「1 回で経路が区別される」ことを確かめる
4. 放射のパワーと冷却時間を、積分と常微分方程式で確かめる
5. 単粒子と遠方ペアの統計誤差の式を乱数で確かめる
6. 気体の衝突・粒子ごとの反跳・共通の力を 1 試行ずつ引き、2 値の測定結果から σ を推定し直す
"""
import json
from math import pi

import numpy as np
from scipy.constants import c as C, hbar, k as KB
from scipy.integrate import quad, solve_ivp

import floor as f
import sources as src
from floor import Floor, POINTS, T, UM, cs, est, ph

OUT = f.HERE / "results"


def blackbody_integrals(temp=6.0):
    """Λ = ∫ dk [c k²/π² n̄(k)] σ(k) ⟨q²⟩/6。散乱は σ = (8π/3)k⁴R⁶β²、⟨q²⟩ = 2k²。吸収は σ = 4πkR³Im β、⟨q²⟩ = k²。"""
    kt = src.kth(temp)
    occupation = lambda k: 1 / np.expm1(k / kt)
    flux = lambda k: C * k**2 / pi**2 * occupation(k)
    angle = quad(lambda mu: 3 / 8 * (1 + mu**2) * 2 * (1 - mu), -1, 1)[0]          # ⟨q²⟩/k²
    sc = quad(lambda k: flux(k) * 8 * pi / 3 * k**4 * src.RADIUS**6 * src.BETA**2 * angle * k**2 / 6, 0, 80 * kt)[0]
    im = 1e-4
    ab = quad(lambda k: flux(k) * 4 * pi * k * src.RADIUS**3 * im * k**2 / 6, 0, 80 * kt)[0]
    small = 0.1 * UM
    return dict(temp_K=temp, mean_q2_over_k2=angle,
                scatter_ratio=sc / src.bb_scatter(temp), absorb_ratio=ab / src.bb_absorb(temp, im),
                scatter_small_L_ratio=src.bb_scatter_exact(small, temp) / (src.bb_scatter(temp) * small**2),
                absorb_small_L_ratio=src.bb_absorb_exact(small, temp, im) / (src.bb_absorb(temp, im) * small**2),
                scatter_finite_L=[dict(temp_K=t, L_um=L, exact_over_quadratic=src.bb_scatter_exact(L * UM, t)
                                       / (src.bb_scatter(t) * (L * UM) ** 2))
                                  for t in (4.0, 8.0, 10.0) for L in (5.5, 7.75, 10.0)])


def coherence_mc(n=4_000_000):
    """光子を 1 個ずつ引く。波数は k⁶n̄(k)（流れ × 断面積）、入射は等方、散乱は (1+cos²θ)。"""
    rng = np.random.default_rng(31)
    x = rng.gamma(7.0, 1.0, n)
    w = 1 / -np.expm1(-x)                                   # x⁶e⁻ˣ から x⁶/(eˣ−1) への重み
    unit = lambda: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(rng.standard_normal((n, 3)))
    n_in, n_out = unit(), unit()
    w = w * (1 + np.sum(n_in * n_out, axis=1) ** 2)
    qx = x * (n_in[:, 0] - n_out[:, 0])                     # kT/ħc を単位とする運動量移行の x 成分
    rows = []
    for temp, dist in ((4.0, 20.0), (8.0, 10.0), (8.0, 20.0), (10.0, 20.0)):
        a = qx * src.kth(temp) * dist * UM
        num, den = w * qx**2 * np.cos(a), w * qx**2
        rho = num.sum() / den.sum()
        se = np.std(num - rho * den) / den.mean() / np.sqrt(n)
        rows.append(dict(temp_K=temp, D_um=dist, mc=float(rho), standard_error=float(se),
                         quadrature=src.bb_coherence(dist * UM, temp)))
    return rows


def gas_kicks(temp=4.0, m=src.M_HE, n=2_000_000):
    """球に当たる分子を 1 個ずつ引く（鏡面反射）。速さは流れの重み v³exp(−mv²/2kT)、当たる位置は断面で一様。"""
    rng = np.random.default_rng(32)
    v = np.sqrt(2 * KB * temp / m * rng.gamma(2.0, 1.0, n))
    cos_i = np.sqrt(rng.random(n))
    q = 2 * m * v * cos_i                                   # 法線方向の運動量移行
    mu = 2 * rng.random(n) - 1                              # 法線と重ね合わせ方向のなす角（等方）
    rows = [dict(L_nm=L, loss=float(1 - np.mean(np.cos(q * mu * L * 1e-9 / hbar)))) for L in (0.01, 0.1, 1.0, 10.0, 100.0)]
    lam = np.mean((q * mu) ** 2) / (2 * hbar**2)            # 1 回の衝突あたりの局在化係数
    return dict(temp_K=temp, mean_q2_over_8mkT=float(np.mean(q**2) / (8 * m * KB * temp)),
                lambda_ratio=float(lam * src.gas_rate(1.0, temp, m) / src.gas_lambda(1.0, temp, m)),
                mean_speed_ratio=float(np.mean(1 / v) ** -1 / src.mean_speed(temp, m)),
                kick_times_L_over_hbar_at_5p5um=float(np.median(q) * 5.5 * UM / hbar),
                decoherence_per_collision=rows)


def emission():
    kt = lambda t: src.kth(t)
    im = 1e-4
    power = lambda t: quad(lambda k: C * k**2 / pi**2 / np.expm1(k / kt(t)) * 4 * pi * k * src.RADIUS**3 * im * hbar * C * k,
                           0, 80 * kt(t))[0]
    sol = solve_ivp(lambda _, y: -power(y[0]) / src.heat_capacity(y[0]), (0, src.cooling_time(100.0, 10.0, im)), [100.0],
                    rtol=1e-8, atol=1e-10)
    return dict(power_ratio=power(20.0) / src.emit_power(20.0, im), ode_end_temp_K=float(sol.y[0, -1]), formula_end_temp_K=10.0,
                heat_capacity_10K_J_per_K=src.heat_capacity(10.0))


def statistics(reps=20000):
    rng = np.random.default_rng(33)
    rows = []
    for rate, n in ((0.0064, 6000), (0.020, 2200)):
        v = np.exp(-rate * T)
        est_rate = -np.log(2 * rng.binomial(n, (1 + v) / 2, reps) / n - 1) / T
        rows.append(dict(kind="単粒子", rate=rate, shots=n, mc_sd=float(est_rate.std()), formula_sd=float(f.single_sd(rate, n))))
    fl = Floor(gas=src.gas_rate(1e-15, 4.0), common=0.0026)
    p, m, c, u = f.far_pair(5.5, fl)
    n = 4_000_000
    yy, xx = (np.exp(-m) - np.exp(-p)) / 2, (np.exp(-m) + np.exp(-p)) / 2
    y = 2 * rng.binomial(n // 2, (1 + yy) / 2, reps) / (n // 2) - 1
    x = 2 * rng.binomial(n // 2, (1 + xx) / 2, reps) / (n // 2) - 1
    got = -np.log((x - y) / (x + y)) / (4 * T)
    rows.append(dict(kind="遠方ペア", rate=c + u, shots=n, mc_sd=float(got.std()), formula_sd=float(f.pair_sd(p, m, n)),
                     mc_mean=float(got.mean())))
    P, M = (float(v[0]) for v in cs.pm(np.array([100.0]), 5.5))
    a, uu = (float(v) for v in ph.rates(100.0, 5.5))
    legacy = float(f.pair_sd(P + 2 * T * (a + uu), M + 2 * T * (a - uu), 1.0))
    return rows, dict(pair_sd_unit=legacy, calibration_spec_unit=float(cs.interferometer_stat(5.5, 100.0, 1.0)),
                      newton_u_100um=float(cs.newton_u(100.0, 5.5)), full_u_100um=float(ph.rates(100.0, 5.5)[1]))


def one_campaign(rng, key, true, seen, total, m):
    """1 回のキャンペーン。校正のセンサーには seen のフロアしか見えない。気体は当たった試行の結果を無相関にする。"""
    L, ds = POINTS[key]
    z = []
    for i, dist in enumerate(ds):
        ch = {k: float(v[i]) for k, v in cs.channels(ds, L).items()}

        def phases(n, fl, dp=None):
            g, c = (float(v[i]) for v in f.rates(ds, L, fl))
            local = max(g - fl.gas - abs(c), 0.0)           # 丸めで負にならないようにする
            xa, xb = rng.normal(0, np.sqrt(2 * T * local), (2, n))
            shared = rng.normal(0, np.sqrt(2 * T * abs(c)), n)
            common = rng.normal(0, np.sqrt(2 * T * ch["vib"]), n)
            anti = rng.normal(0, np.sqrt(2 * T * (ch["cp_jitter"] + ch["cp_position"])), n)
            fa, fb = xa + shared + common + anti, xb + np.sign(c) * shared + common - anti
            if dp is not None:
                a, u = dp
                la, lb = rng.normal(0, np.sqrt(2 * T * (a - abs(u))), (2, n))
                s = rng.normal(0, np.sqrt(2 * T * abs(u)), n)
                fa, fb = fa + la + s, fb + lb + np.sign(u) * s
            return fa, fb

        fa, fb = phases(m, seen)
        p_hat, m_hat = np.var(fa + fb, ddof=1) / 2, np.var(fa - fb, ddof=1) / 2
        a, u = (float(x[i]) for x in ph.rates(np.asarray(ds), L))
        n = total // 2
        ta, tb = phases(n, true, (a, u))
        alive = rng.random(n) < np.exp(-2 * T * true.gas)       # どちらの粒子にも気体が当たらなかった試行
        top = max(p_hat, m_hat)
        yy = rng.random(n) < (np.exp(m_hat - top) + np.exp(p_hat - top)) / 2
        mean = np.where(yy, np.sin(ta) * np.sin(tb), np.sign(m_hat - p_hat) * np.cos(ta) * np.cos(tb)) * alive
        score = np.where(rng.random(n) < (1 + mean) / 2, 1.0, -1.0)
        z.append(np.exp(top) * score.mean())
    return float(est.invert_scores(np.array(z), L, tuple(ds)))


def sample_level(reps=400):
    gas = src.gas_rate(1e-15, 4.0)
    cases = [("気体 0.020 と粒子ごとの反跳 0.020 を校正が見ない", Floor(gas=0.020, local=0.020), Floor()),
             ("共通の力 0.0026 を校正が見ない", Floor(gas=gas, common=0.0026), Floor()),
             ("共通の力 0.0026 を校正が見る（気体は見ない）", Floor(gas=gas, common=0.0026), Floor(common=0.0026))]
    rows = []
    for i, (name, true, seen) in enumerate(cases):
        rng = np.random.default_rng(5200 + i)
        out = np.array([one_campaign(rng, "A", true, seen, 450000, 5000) for _ in range(reps)])
        se = float(np.nanstd(out) / np.sqrt(reps))
        predicted = f.bias("A", true, seen)
        rows.append(dict(case=name, reps=reps, mean_bias_um=float(np.nanmean(out) - 10), standard_error_um=se,
                         predicted_bias_um=predicted, sd_um=float(np.nanstd(out)),
                         deviation_in_se=float((np.nanmean(out) - 10 - predicted) / se)))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    stats, units = statistics()
    checks = dict(blackbody_integrals=blackbody_integrals(), coherence_mc=coherence_mc(), gas_kicks=gas_kicks(),
                  emission=emission(), statistics=stats, units=units)
    for k, v in checks.items():
        print(k, v)
    checks["sample_level"] = sample_level()
    print("sample_level", checks["sample_level"])
    (OUT / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
