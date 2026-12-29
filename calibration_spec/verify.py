"""spec.py とは別の経路での検算。results/checks.json を書く。

実行: py -3.14 -B calibration_spec/verify.py
1. 位相を雑音源ごとに 1 試行ずつ引き、2 値の測定結果から σ を推定し直す（カイ二乗と二項分布の近道を使わない）
2. 交換時刻ずれ → カシミール差位相の式を、軌道の数値積分で確かめる
3. 相対位置雑音の式の時間平均を、別の求積で確かめる
4. ランダムウォークの変動を校正と本測定ではさむ式を乱数で確かめる
5. 干渉計の 2 値出力だけで相関率を決めるときの誤差の式を乱数で確かめる
"""
import json
from dataclasses import replace

import numpy as np

import spec as s
from spec import BASE, POINTS, T, est, ph

OUT = s.HERE / "results"


def phases(rng, n, c, dp=None):
    """雑音源ごとに正規乱数を引いて (φA, φB) を作る。c は channels() の 1 地点ぶん。"""
    local = c["floor_g"] - c["floor"]
    xa, xb = rng.normal(0, np.sqrt(2 * T * local), (2, n))
    common = rng.normal(0, np.sqrt(2 * T * (c["floor"] + c["vib"])), n)
    anti = rng.normal(0, np.sqrt(2 * T * (c["cp_jitter"] + c["cp_position"])), n)
    fa, fb = xa + common + anti, xb + common - anti
    if dp is not None:
        a, u = dp
        la, lb = rng.normal(0, np.sqrt(2 * T * (a - abs(u))), (2, n))
        shared = rng.normal(0, np.sqrt(2 * T * abs(u)), n)
        fa, fb = fa + la + shared, fb + lb + np.sign(u) * shared
    return fa, fb


def one_campaign(rng, key, true, cal, total, m):
    """1 回のキャンペーン。校正は cal の装置、本測定は true の装置で位相を引く。"""
    L, ds = POINTS[key]
    z = []
    for i, d in enumerate(ds):
        at = lambda hw: {k: float(v[i]) for k, v in s.channels(ds, L, hw).items()}
        fa, fb = phases(rng, m, at(cal))
        p_hat, m_hat = np.var(fa + fb, ddof=1) / 2, np.var(fa - fb, ddof=1) / 2
        a, u = (float(x[i]) for x in ph.rates(np.asarray(ds), L))
        ta, tb = phases(rng, total // 2, at(true), (a, u))
        top = max(p_hat, m_hat)
        yy = rng.random(total // 2) < (np.exp(m_hat - top) + np.exp(p_hat - top)) / 2
        mean = np.where(yy, np.sin(ta) * np.sin(tb), np.sign(m_hat - p_hat) * np.cos(ta) * np.cos(tb))
        score = np.where(rng.random(total // 2) < (1 + mean) / 2, 1.0, -1.0)
        z.append(np.exp(top) * score.mean())
    return float(est.invert_scores(np.array(z), L, tuple(ds)))


def sample_level(reps=600):
    rows = []
    cases = [("ずれなし", BASE), ("校正時の時刻ずれ +30%、振動 −10%", BASE.scaled(jitter=1.3, vib=0.9)),
             ("ずれなし（別の乱数列）", BASE)]
    for i, (name, cal) in enumerate(cases):
        rng = np.random.default_rng(4100 + i)
        out = np.array([one_campaign(rng, "A", BASE, cal, 450000, 5000) for _ in range(reps)])
        se = float(np.nanstd(out) / np.sqrt(reps))
        predicted = s.bias("A", BASE, cal)
        rows.append(dict(case=name, reps=reps, mean_bias_um=float(np.nanmean(out) - 10), standard_error_um=se,
                         predicted_bias_um=predicted, sd_um=float(np.nanstd(out)),
                         deviation_in_se=float((np.nanmean(out) - 10 - predicted) / se)))
    return rows


def jitter_formula(L=5.5, D=18.5, jitter=1e-8, n=ph.N):
    """UDD-64 の交換時刻を 1 回ずつずらし、差位相の変化を軌道の求積で直接求める。"""
    H = lambda ell: ph.C7 * ((D - ell) ** -7 - (D + ell) ** -7)
    centers = T * np.sin(np.pi * np.arange(1, n + 1) / (2 * n + 2)) ** 2
    x, w = np.polynomial.legendre.leggauss(64)

    def phase(c):
        edges = np.concatenate([[0.0], np.column_stack([c - ph.TAU / 2, c + ph.TAU / 2]).ravel(), [T]])
        total, sign = 0.0, 1.0
        for k in range(len(edges) - 1):
            t0, t1 = edges[k], edges[k + 1]
            if k % 2 == 0:                      # 保持
                total += sign * H(L) * (t1 - t0)
            else:                               # すれ違い（余弦で反転）
                th = np.pi * (x + 1) / 2
                total += sign * (t1 - t0) / 2 * np.sum(w * H(L * np.cos(th)))
                sign = -sign
        return total

    # 位相は各交換時刻について線形なので、1 回ずつ動かした勾配から分散を乱数なしで求める
    base, h = phase(centers), 1e-7
    grad = np.array([(phase(centers + h * (np.arange(n) == k)) - phase(centers - h * (np.arange(n) == k))) / (2 * h)
                     for k in range(n)])
    rate = jitter**2 * np.sum(grad**2) / 2 / (4 * T)        # M = Var/2 = 4T q
    model = float(ph.environment(D, L, jitter=jitter)["cp_jitter"])
    return dict(direct_rate=float(rate), model_rate=model, ratio=float(rate / model),
                gradient_over_2H=float(np.abs(grad).mean() / (2 * H(L))), ideal_phase_rad=float(base))


def position_formula(L=5.5, D=18.5, white=0.10):
    """白色の相対位置雑音 w: Var(差位相) = (w²/2) ∫J² dt を時間の台形則で積分する。"""
    J = lambda ell: 7 * ph.C7 * ((D - ell) ** -8 - (D + ell) ** -8)
    th = np.linspace(0, np.pi, 20001)
    ramp = np.trapezoid(J(L * np.cos(th)) ** 2, th) / np.pi          # 1 回のすれ違いの時間平均
    integral = (T - ph.N * ph.TAU) * J(L) ** 2 + ph.N * ph.TAU * ramp
    rate = (white * 1e-6) ** 2 / 2 * integral / 2 / (4 * T)
    model = float(ph.environment(D, L, white=white)["cp_position"])
    return dict(direct_rate=float(rate), model_rate=model, ratio=float(rate / model))


def drift_formula(days=26.6, rate=0.05, steps=2**14, reps=4000):
    """ランダムウォーク W(t) について、各周期の前 1/8 を校正、残りを本測定として平均の差を取る。"""
    rng = np.random.default_rng(55)
    walk = np.cumsum(rng.normal(0, rate * np.sqrt(days / steps), (reps, steps)), axis=1)
    rows = []
    for cycles in (1, 4, 16, 64):
        block = walk.reshape(reps, cycles, steps // cycles)
        cut = block.shape[2] // 8
        diff = (block[:, :, cut:].mean(axis=2) - block[:, :, :cut].mean(axis=2)).mean(axis=1)
        rows.append(dict(cycles=cycles, mc_sd=float(diff.std()), formula_sd=float(s.drift_sd(rate, days, cycles))))
    return rows


def interferometer_formula(L=5.5, D=100.0, n=2_000_000, reps=20000):
    rng = np.random.default_rng(66)
    P, M = s.pm(np.array([D]), L)
    a, u = ph.rates(np.array([D]), L)
    p, m = float(P[0] + 2 * T * (a[0] + u[0])), float(M[0] + 2 * T * (a[0] - u[0]))
    yy, xx = (np.exp(-m) - np.exp(-p)) / 2, (np.exp(-m) + np.exp(-p)) / 2
    y = 2 * rng.binomial(n // 2, (1 + yy) / 2, reps) / (n // 2) - 1
    x = 2 * rng.binomial(n // 2, (1 + xx) / 2, reps) / (n // 2) - 1
    b_plus_u = -np.log((x - y) / (x + y)) / (4 * T)
    env = ph.environment(np.array([D]), L)
    return dict(mc_sd=float(b_plus_u.std()), formula_sd=float(s.interferometer_stat(L, D, n)),
                mean=float(b_plus_u.mean()), expected=float(env["b"][0] + u[0]), newton_u=float(s.newton_u(D, L)))


def linearity():
    """線形応答の重みと、非線形のまま解いた偏りの比較（相対誤差 10%）。"""
    rows = []
    for key in "AB":
        w = s.channel_weight(key)
        for name, ch, rho in (("vib", "vib", 1.1**2 - 1), ("jitter", "cp_jitter", 1.1**2 - 1), ("floor", "floor", 0.1)):
            exact = s.bias(key, BASE, BASE.scaled(**{name: 1.1}))
            rows.append(dict(config=key, item=name, exact_um=exact, linear_um=w[ch] * rho))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    checks = dict(jitter_formula=jitter_formula(), position_formula=position_formula(),
                  drift_formula=drift_formula(), interferometer_formula=interferometer_formula(),
                  linearity=linearity())
    for k, v in checks.items():
        print(k, v)
    checks["sample_level"] = sample_level()
    print("sample_level", checks["sample_level"])
    (OUT / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
