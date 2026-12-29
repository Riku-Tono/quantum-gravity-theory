"""model.py の独立検算。乱数と仮定のスペクトルだけを使う。実機データの裏づけではない。

V1  ローレンツ型雑音 × 瞬時交換: 指数核の漸化式（時間領域・閉じた式）とフィルタ積分
V2  基準スペクトル（f⁻⁴）: 数値で求めた自己相関の二重和（時間領域）とフィルタ積分
V3  16×16 の行列指数（時間依存の率、4 経路の CP 位相を線形化せずに入れる）と閉じた式
V4  静的な横ずれの打ち消し: 4 経路の位相差を線形化せずに時間積分
V5  時間領域モンテカルロ（OU 過程の振動 + 白色の横ずれ + DP + 白色フロア）と閉じた式
"""
import json
import warnings
from math import pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov

import model as m

OUT = Path(__file__).resolve().parent / "results"
CFG = m.Config()


# ------------------------------------------------------------------ V1
def lorentz_exact(times, a_ref, f0, t_total=m.T_HOLD):
    """S = 2A²/(1+(f/f0)²)、瞬時交換のときの ∬ s s' R を漸化式で厳密に求める。"""
    lam, r0 = 2 * pi * f0, pi * a_ref**2 * f0
    edges = np.concatenate([[0.0], times, [t_total]])
    y, total, sign = 0.0, 0.0, 1.0
    for h in np.diff(edges):
        decay = -np.expm1(-lam * h) / lam           # (1 − e^{−λh})/λ
        total += sign * (y * decay + sign * (h - decay) / lam)
        y = y * np.exp(-lam * h) + sign * decay
        sign = -sign
    return 2 * r0 * total


def check_lorentz():
    worst, rows = 0.0, []
    for kind in ("cpmg", "udd"):
        for n in (0, 1, 2, 3, 8, 16, 33, 64):
            seq = m.make_sequence(n, 0.0, "cross", kind)
            for f0 in (0.1, 3.0):
                vib = m.Vibration(a_ref=1.0, f_ref=f0, slope=1.0)
                num = m.vib_variance(seq, vib, CFG) / CFG.coupling**2
                centers = np.array([]) if n == 0 else (m.cpmg_times(n) if kind == "cpmg" else m.udd_times(n))
                exact = lorentz_exact(centers, 1.0, f0)
                rel = abs(num / exact - 1)
                rows.append((kind, n, f0, exact, rel))
                worst = max(worst, rel)
    return worst, rows


# ------------------------------------------------------------------ V2
def cell_autocorrelation(vib, dt, nlag):
    """セル平均した加速度の自己相関 R_k = ∫ S(f) sinc²(f dt) cos(2π f k dt) df。"""
    def integrand(f):
        x = pi * f * dt
        return vib.colored(f) * (1.0 if x == 0 else (np.sin(x) / x) ** 2)
    out = np.empty(nlag)
    top = 60 * vib.f_ref                      # これより上の寄与は (1/60)⁸ で無視できる
    scale = quad(integrand, 0, top, limit=400, epsabs=0, epsrel=1e-13)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")       # 要求精度が丸め誤差の限界に近いという通知
        for k in range(nlag):
            out[k] = scale if k == 0 else quad(integrand, 0, top, weight="cos", wvar=2 * pi * k * dt,
                                               limit=400, epsabs=scale * 1e-13, epsrel=1e-12)[0]
    return out


def check_time_domain(nt=2048):
    vib = m.Vibration(slope=4.0)
    dt = m.T_HOLD / nt
    r = cell_autocorrelation(vib, dt, nt)
    worst, rows = 0.0, []
    grid = np.arange(nt + 1) * dt
    for kind, n in (("cpmg", 0), ("cpmg", 2), ("cpmg", 8), ("cpmg", 16), ("udd", 8), ("udd", 12)):
        centers = np.array([]) if n == 0 else (m.cpmg_times(n) if kind == "cpmg" else m.udd_times(n))
        centers = np.round(centers / dt) * dt            # 格子点に乗せる（両方の計算で同じ時刻を使う）
        seq = m.make_sequence(n, 0.0, "cross", kind, centers=centers)
        s = np.diff(seq.antiderivative(grid)[0]) / dt
        corr = np.correlate(s, s, mode="full")[nt - 1:]   # Σ_i s_i s_{i+k}
        time_dom = (corr[0] * r[0] + 2 * np.sum(corr[1:] * r[1:])) * dt**2
        freq_dom = m.vib_variance(seq, vib, CFG) / CFG.coupling**2
        rel = abs(freq_dom / time_dom - 1)
        rows.append((kind, n, time_dom, freq_dom, rel))
        worst = max(worst, rel)
    return worst, rows


# ------------------------------------------------------------------ V3 / V4
Z = np.diag([1.0, -1.0])
I2 = np.eye(2)
ZA, ZB = np.kron(Z, I2), np.kron(I2, Z)
Y = np.array([[0, -1j], [1j, 0]])
X = np.array([[0, 1.0], [1.0, 0]])
YY, XX = np.kron(Y, Y), np.kron(X, X)
I4 = np.eye(4)


def pair_distances(cfg, sep_vec, delta_vec):
    """枝の組 (00, 01, 10, 11) の距離。枝 0 は +sep/2、枝 1 は −sep/2。B は横に delta ずれる。"""
    d = cfg.d
    out = []
    for za in (1, -1):
        for zb in (1, -1):
            dv = delta_vec + (zb - za) * sep_vec / 2
            out.append(np.sqrt(d**2 + dv @ dv))
    return np.array(out)


def generator(seq, cfg, gamma, c, delta_y, time):
    """時刻 time での 16×16 の生成子（位置射影 Z_A, Z_B から組み立てる）。"""
    th = float(seq.theta(time))
    if seq.mode == "rotate":
        sep_vec, sep, weight = cfg.L * np.array([np.cos(th), np.sin(th)]), cfg.L, 1.0
    else:
        sep_vec, sep, weight = cfg.L * np.array([np.cos(th), 0.0]), cfg.L * np.cos(th), np.cos(th) ** 2
    r = pair_distances(cfg, sep_vec, np.array([delta_y, 0.0]))
    h = np.diag(-cfg.c7 * r**-7 - m.K_DP * m.kernel(r / m.SIGMA))     # CP と正則化した重力（rad/s）
    big_g = float(m.dp_a(sep)) + gamma * weight
    v = float(m.dp_u(cfg.d, sep)) + c * weight
    rates = np.array([[big_g, v], [v, big_g]]) / 2
    gen = -1j * (np.kron(h, I4) - np.kron(I4, h.T))
    for i, zi in enumerate((ZA, ZB)):
        for j, zj in enumerate((ZA, ZB)):
            gen = gen + rates[i, j] * (np.kron(zi, zj.T) - 0.5 * (np.kron(zj @ zi, I4) + np.kron(I4, (zj @ zi).T)))
    return gen


def liouville_yy(seq, cfg, gamma, c, delta_y=0.0, substeps=40):
    """行列指数を時間順に掛け合わせる。保持は 1 区間、交換中は細かく刻む。YY と XX を返す。"""
    rho = np.full((4, 4), 0.25, complex).reshape(16)
    x, w = leggauss(3)
    for t0, t1, ramp in zip(seq.t[:-1], seq.t[1:], seq.ramp):
        if t1 <= t0:
            continue
        pieces = substeps if ramp else 1
        h = (t1 - t0) / pieces
        for k in range(pieces):
            a = t0 + k * h
            if ramp:      # 刻みの中の生成子は 3 点ガウス求積で平均する
                gen = sum(wi / 2 * generator(seq, cfg, gamma, c, delta_y, a + h * (xi + 1) / 2) for xi, wi in zip(x, w))
            else:
                gen = generator(seq, cfg, gamma, c, delta_y, a + h / 2)
            rho = expm(gen * h) @ rho
    rho = rho.reshape(4, 4)
    assert abs(np.trace(rho) - 1) < 1e-10
    return np.trace(YY @ rho).real, np.trace(XX @ rho).real


def check_liouville():
    """白色フロアと DP を入れ、静的な横ずれはガウス・エルミート求積で平均する。"""
    floor = m.Floor(0.020, 0.005)
    nodes, weights = hermgauss(24)
    worst, rows = 0.0, []
    cases = [("交換なし", m.make_sequence(0), 0.2e-12),
             ("すれ違い CPMG-4", m.make_sequence(4, 0.4, "cross", "cpmg"), 30e-12),
             ("すれ違い UDD-6", m.make_sequence(6, 0.05, "cross", "udd"), 30e-12),
             ("往復回転 CPMG-4", m.make_sequence(4, 0.4, "rotate", "cpmg", turns="windunwind"), 30e-12)]
    for name, seq, sigma in cases:
        yy = xx = 0.0
        for x, w in zip(nodes, weights):
            a, b = liouville_yy(seq, CFG, floor.gamma, floor.c, delta_y=sqrt(2) * sigma * x)
            yy += w * a / sqrt(pi)
            xx += w * b / sqrt(pi)
        # 回転方式で z 方向のずれも入れると同じ形になるので、ここでは y 方向だけを比べる
        off = m.Offsets(static=sigma)
        res = m.evaluate(seq, CFG, None, off, floor)
        if seq.mode == "rotate":
            m0 = seq.g_moments(CFG)[0]
            v_off = CFG.kappa() ** 2 * sigma**2 * m0[0] ** 2       # y 成分のみ
            t = seq.T
            ia, iu = seq.dp_integrals(CFG)
            p = 2 * t * (floor.gamma + floor.c) + 2 * (ia + iu)
            mm = 2 * t * (floor.gamma - floor.c) + 2 * (ia - iu) + v_off / 2
            pred = m.yy_xx(p, mm)
        else:
            pred = (res["yy_dp"], res["xx_dp"])
        err = max(abs(yy - pred[0]), abs(xx - pred[1]))
        rows.append((name, sigma, yy, pred[0], xx, pred[1], err))
        worst = max(worst, err)
    return worst, rows


def static_phase(seq, cfg, delta_vec):
    """静的な横ずれ δ が作る 01–10 位相 ∫(V01−V10)/ħ dt を線形化せずに求める。"""
    x, w = leggauss(64)
    total = 0.0
    for t0, t1 in zip(seq.t[:-1], seq.t[1:]):
        if t1 <= t0:
            continue
        tt = (t0 + t1) / 2 + (t1 - t0) / 2 * x
        for ti, wi in zip(tt, (t1 - t0) / 2 * w):
            th = float(seq.theta(ti))
            sep = cfg.L * (np.array([np.cos(th), np.sin(th)]) if seq.mode == "rotate" else np.array([np.cos(th), 0.0]))
            r = pair_distances(cfg, sep, delta_vec)
            total += wi * (-cfg.c7) * (r[1] ** -7 - r[2] ** -7)
    return total


def check_static():
    rows = []
    for name, seq in (("交換なし", m.make_sequence(0)),
                      ("すれ違い UDD-64 (1 ms)", m.make_sequence(64, 1e-3, "cross", "udd")),
                      ("往復回転 UDD-64 (1 ms)", m.make_sequence(64, 1e-3, "rotate", "udd", turns="windunwind")),
                      ("すれ違い CPMG-3 (1 ms)", m.make_sequence(3, 1e-3, "cross", "cpmg"))):
        for delta in (1e-13, 1e-9, 1e-7):
            exact = static_phase(seq, CFG, np.array([delta, 0.7 * delta]))
            m0 = seq.g_moments(CFG)[0]
            linear = -CFG.kappa() * (delta * m0[0] + 0.7 * delta * m0[1] * (seq.mode == "rotate"))
            rows.append((name, delta, exact, linear))
    return rows


# ------------------------------------------------------------------ V5
class CascadeOU:
    """S(f) = 2A² / (1+(f/f0)²)²。白色雑音を 1 次の低域フィルタ 2 段に通した過程。"""
    a_white = 0.0

    def __init__(self, a_ref, f0):
        self.a_ref, self.f0 = a_ref, f0

    def colored(self, f):
        return 2 * self.a_ref**2 / (1 + (np.asarray(f) / self.f0) ** 2) ** 2


def monte_carlo(trials=240000, nt=4096, seed=20261228):
    rng = np.random.default_rng(seed)
    seq = m.make_sequence(4, 0.3, "cross", "cpmg")
    floor = m.Floor(0.020, 0.005)
    off = m.Offsets(static=20e-12, drift=0.0, white=0.35e-12)
    f0 = 0.1
    probe = CascadeOU(1.0, f0)
    unit = m.vib_variance(seq, probe, CFG)
    vib = CascadeOU(sqrt(0.9 / unit), f0)            # 位相の分散が 0.9 rad² になる強さに合わせる
    pred = m.evaluate(seq, CFG, vib, off, floor)

    dt = seq.T / nt
    mid = (np.arange(nt) + 0.5) * dt
    th = seq.theta(mid)
    s_bar = np.diff(seq.antiderivative(np.arange(nt + 1) * dt)[0]) / dt
    sep = CFG.L * np.cos(th)
    # 2 段の OU 過程を厳密に離散化（状態 x1, x2。x2 が加速度）
    lam = 2 * pi * f0
    f_mat = np.array([[-lam, 0.0], [lam, -lam]])
    q_c = np.array([[2 * lam * (pi * vib.a_ref**2 * f0), 0.0], [0.0, 0.0]])   # x1 の定常分散 πA²f0
    stat = solve_continuous_lyapunov(f_mat, -q_c)
    phi_d = expm(f_mat * dt)
    q_d = stat - phi_d @ stat @ phi_d.T
    chol_stat, chol_q = np.linalg.cholesky(stat), np.linalg.cholesky(q_d + 1e-30 * np.eye(2))
    # 局所的な白色雑音（DP + フロア）: 和と差の分散を時間積分
    big_g = m.dp_a(sep) + floor.gamma * np.cos(th) ** 2
    v = m.dp_u(CFG.d, sep) + floor.c * np.cos(th) ** 2
    var_sum, var_diff = 4 * np.sum(big_g + v) * dt, 4 * np.sum(big_g - v) * dt
    batch, acc_yy, acc_xx, acc2 = 20000, 0.0, 0.0, 0.0
    for _ in range(trials // batch):
        x = rng.standard_normal((batch, 2)) @ chol_stat.T
        phi_vib = np.zeros(batch)
        phase_o = np.zeros(batch)
        delta0 = off.static * rng.standard_normal(batch)
        for k in range(nt):
            phi_vib += CFG.coupling * s_bar[k] * x[:, 1] * dt
            delta = delta0 + off.white / sqrt(2 * dt) * rng.standard_normal(batch)
            r01 = np.sqrt(CFG.d**2 + (delta - sep[k]) ** 2)
            r10 = np.sqrt(CFG.d**2 + (delta + sep[k]) ** 2)
            phase_o += -CFG.c7 * (r01**-7 - r10**-7) * dt
            x = x @ phi_d.T + rng.standard_normal((batch, 2)) @ chol_q.T
        e_sum = sqrt(var_sum) * rng.standard_normal(batch)
        e_diff = sqrt(var_diff) * rng.standard_normal(batch)
        pa = phi_vib + (e_sum + e_diff) / 2 + phase_o / 2
        pb = phi_vib + (e_sum - e_diff) / 2 - phase_o / 2
        yy = np.sin(pa) * np.sin(pb)
        acc_yy += yy.sum()
        acc2 += (yy**2).sum()
        acc_xx += (np.cos(pa) * np.cos(pb)).sum()
    n = (trials // batch) * batch
    mean = acc_yy / n
    se = sqrt((acc2 / n - mean**2) / n)
    return dict(trials=n, yy_mc=mean, yy_se=se, yy_model=pred["yy_dp"], xx_mc=acc_xx / n,
                xx_model=pred["xx_dp"], z_score=(mean - pred["yy_dp"]) / se,
                c_vib=pred["c_vib"], gamma_off=pred["gamma_off"])


def main():
    OUT.mkdir(exist_ok=True)
    report = {}
    w1, rows1 = check_lorentz()
    print(f"V1 ローレンツ型・瞬時交換 {len(rows1)} 条件: 最大相対差 {w1:.3g}")
    report["V1_lorentz"] = dict(cases=len(rows1), max_rel_error=w1)
    assert w1 < 2e-4
    w2, rows2 = check_time_domain()
    for row in rows2:
        print("   ", row)
    print(f"V2 f⁻⁴ スペクトルの時間領域二重和 {len(rows2)} 条件: 最大相対差 {w2:.3g}")
    report["V2_time_domain"] = dict(cases=len(rows2), max_rel_error=w2)
    assert w2 < 1e-3
    w3, rows3 = check_liouville()
    for row in rows3:
        print("   ", row)
    print(f"V3 16×16 行列指数 {len(rows3)} 条件: YY・XX の最大絶対差 {w3:.3g}")
    report["V3_liouville"] = dict(cases=len(rows3), max_abs_error=w3)
    assert w3 < 2e-6
    rows4 = check_static()
    for row in rows4:
        print("   ", row)
    report["V4_static_phase"] = [dict(case=a, offset_m=b, exact_rad=c, linear_rad=d) for a, b, c, d in rows4]
    mc = monte_carlo()
    print("V5 モンテカルロ", mc)
    report["V5_monte_carlo"] = mc
    assert abs(mc["z_score"]) < 3.5
    (OUT / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
