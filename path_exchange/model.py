"""経路交換による低周波振動の打ち消しと、カシミール項に強い配置の評価モデル。

単位: 長さ m、時間 s、率 s⁻¹、加速度 ASD m/s²/√Hz（片側）、位置 ASD m/√Hz（片側）。
ここにある環境雑音のスペクトルと白色フロアは設計上の仮定で、実機の測定値ではない。

記号（environment_bound/README.md と同じ規約）
    各粒子の経路位相 φA, φB。分散 2γt、共分散 2ct。
    P = Var(φA+φB)/2,  M = Var(φA−φB)/2  （DP の寄与も同じ形で足す）
    YY = (e^{−M} − e^{−P})/2,  XX = (e^{−M} + e^{−P})/2
    交換なし・白色雑音なら P = 2t(Γ+v), M = 2t(Γ−v) に戻る。
"""
from dataclasses import dataclass, field
from math import erf, hypot, pi, sqrt
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.constants import G, hbar, c as C_LIGHT
from scipy.special import erf as erf_array
from scipy.stats import binom, chi2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "environment_bound"))
from calibrate import ALPHA_CAL, ALPHA_TEST, N_CAL, N_SIGNAL, RATE_CAP, cutoff, envelope  # noqa: E402

MASS = 1e-14          # kg
SIGMA = 10e-6         # DP の正則化幅
T_HOLD = 5.0          # 事前に固定した保持時間
K_DP = G * MASS**2 / (hbar * SIGMA)
RESERVE = 0.0025      # 校正 A の移行余裕（s⁻¹）
L_REF = D_REF = 10e-6


# ---------------------------------------------------------------- DP の率
def kernel(x):
    """erf(x/2)/x。x は σ 単位（配列可）。"""
    x = np.asarray(x, float)
    safe = np.where(x == 0, 1.0, x)
    return np.where(x == 0, 1 / sqrt(pi), erf_array(safe / 2) / safe)


def dp_a(sep):
    """枝の間隔 sep のときの局所 DP 位相緩和率 a。"""
    return K_DP * (kernel(0.0) - kernel(np.abs(sep) / SIGMA))


def dp_u(d, sep):
    """粒子間距離 d、両粒子とも枝の間隔 sep（同じ向き）のときの DP 相関率 u。"""
    return K_DP * (kernel(d / SIGMA) - kernel(np.hypot(d, sep) / SIGMA))


# ---------------------------------------------------------------- 配置
@dataclass(frozen=True)
class Config:
    """垂直配置。粒子間距離 d、重ね合わせ幅 L、球の材質。"""
    name: str = "基準（ダイヤモンド球）"
    d: float = D_REF
    L: float = L_REF
    density: float = 3500.0
    eps_r: float = 5.7        # 静的比誘電率。metal=True のときは使わない
    metal: bool = False

    @property
    def radius(self):
        return (3 * MASS / (4 * pi * self.density)) ** (1 / 3)

    @property
    def c7(self):
        """遅延カシミール・ポルダー相互作用 V = −ħ C7 / r⁷ の係数（m⁷ rad/s）。
        誘電体球: 23 c R⁶ [(ε−1)/(ε+2)]² / 4π。完全導体球: 143 c R⁶ / 16π（磁気分極を含む）。
        どちらも点双極子近似で、r ≫ R と零温度の遅延領域を仮定する。
        """
        r6 = self.radius**6
        if self.metal:
            return 143 * C_LIGHT * r6 / (16 * pi)
        return 23 * C_LIGHT * r6 * ((self.eps_r - 1) / (self.eps_r + 2)) ** 2 / (4 * pi)

    def kappa(self, sep=None):
        """相対横ずれ δ に対する 01–10 位相の感度 κ（rad/s/m）。枝の間隔 sep は符号つき。"""
        s = self.L if sep is None else sep
        return 14 * self.c7 * s / (self.d**2 + s**2) ** 4.5

    @property
    def cp_zz(self):
        """対称な配置での CP の ZZ 位相周波数（rad/s）。YY とは可換。"""
        return self.c7 * (self.d**-7 - hypot(self.d, self.L) ** -7)

    @property
    def coupling(self):
        """一様加速度 → 経路位相の感度 mL/ħ（rad s/m）。"""
        return MASS * self.L / hbar

    @property
    def a(self):
        return float(dp_a(self.L))

    @property
    def u(self):
        return float(dp_u(self.d, self.L))


# ---------------------------------------------------------------- 交換シーケンス
def cpmg_times(n, t=T_HOLD):
    return (np.arange(1, n + 1) - 0.5) * t / n


def udd_times(n, t=T_HOLD):
    return t * np.sin(pi * np.arange(1, n + 1) / (2 * n + 2)) ** 2


def _snap(x):
    return np.round(x, 14)


_FREQ = {}


@dataclass
class Sequence:
    """経路交換の時刻表。枝の間隔ベクトルの向きを角度 θ(t) の折れ線で持つ。

    mode="cross":  枝を同じ直線上ですれ違わせる。枝の間隔は L cos θ、加速度への感度は cos θ のみ。
                   すれ違いの間は DP の率が下がる。
    mode="rotate": 重ね合わせ軸を粒子間の軸のまわりに回す。枝の間隔は常に L、
                   感度は (cos θ, sin θ) の 2 成分。DP の率と対称な ZZ 項は変わらない。
    両粒子に同じ時刻表を同時に適用する。
    eps: 交換前後の枝の間隔の相対非対称（cos θ に定数 eps/2 を足す近似）。
    jitter: 各交換の時刻ずれの標準偏差（独立なガウス乱数）。
    """
    t: np.ndarray                 # 区切り時刻（0 から T まで、非減少）
    th: np.ndarray                # 区切り時刻での θ
    mode: str = "cross"
    n: int = 0                    # 交換回数
    tau: float = 0.0              # 1 回の交換にかける時間
    eps: float = 0.0
    jitter: float = 0.0
    label: str = ""
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.t, self.th = np.asarray(self.t, float), np.asarray(self.th, float)
        if self.mode not in ("rotate", "cross"):
            raise ValueError(self.mode)
        if self.t[0] != 0 or np.any(np.diff(self.t) < -1e-12):
            raise ValueError("交換どうしが重なるか、保持時間からはみ出している")
        self.T = float(self.t[-1])
        dur = np.diff(self.t)
        dth = np.diff(self.th)
        self.ramp = (dur > 0) & (dth != 0)
        self.rate = np.where(self.ramp, dth / np.where(dur > 0, dur, 1.0), 0.0)
        self.cos0, self.sin0 = _snap(np.cos(self.th[:-1])), _snap(np.sin(self.th[:-1]))
        cos1, sin1 = _snap(np.cos(self.th[1:])), _snap(np.sin(self.th[1:]))
        r = np.where(self.ramp, self.rate, 1.0)
        dc = np.where(self.ramp, (sin1 - self.sin0) / r, self.cos0 * dur)
        ds = np.where(self.ramp, (self.cos0 - cos1) / r, self.sin0 * dur)
        self.cum_c = np.concatenate([[0.0], np.cumsum(dc)])
        self.cum_s = np.concatenate([[0.0], np.cumsum(ds)])
        self.ramp_time = float(np.sum(dur[self.ramp]))

    def _locate(self, x):
        i = np.clip(np.searchsorted(self.t, x, side="right") - 1, 0, len(self.t) - 2)
        return i, x - self.t[i]

    def theta(self, x):
        i, dx = self._locate(np.asarray(x, float))
        return self.th[i] + self.rate[i] * dx

    def antiderivative(self, x):
        """∫₀ˣ cos θ と ∫₀ˣ sin θ を閉じた式で返す（数値積分の DC 漏れを避けるため）。"""
        i, dx = self._locate(np.asarray(x, float))
        rate, ramp = self.rate[i], self.ramp[i]
        r = np.where(ramp, rate, 1.0)
        ang = self.th[i] + rate * dx
        ic = self.cum_c[i] + np.where(ramp, (np.sin(ang) - self.sin0[i]) / r, self.cos0[i] * dx)
        isn = self.cum_s[i] + np.where(ramp, (self.cos0[i] - np.cos(ang)) / r, self.sin0[i] * dx)
        return ic, isn

    # ---- 周波数領域
    def window(self, nt=2**18, pad=32):
        """片側周波数 f と感度の窓関数 |s̃_y(f)|² + |s̃_z(f)|² を返す。

        セル平均を閉じた式から作るので DC 応答に離散化の誤差が入らない。
        mode="cross" では z 成分は物理的に存在しないので y 成分だけになる。
        """
        key = (nt, pad)
        fkey = (nt, pad, self.T)
        dt = self.T / nt
        if fkey not in _FREQ:
            f = np.fft.rfftfreq(nt * pad, dt)
            _FREQ[fkey] = f[f <= 1 / (8 * dt)]     # これより上はセル内の位相回転が無視できない
        f = _FREQ[fkey]
        if key not in self._cache:
            ic, isn = self.antiderivative(np.linspace(0.0, self.T, nt + 1))
            w = np.abs(np.fft.rfft(np.diff(ic) / dt + self.eps / 2, nt * pad)[:len(f)] * dt) ** 2
            if self.mode == "rotate":
                w += np.abs(np.fft.rfft(np.diff(isn) / dt, nt * pad)[:len(f)] * dt) ** 2
            if self.jitter:
                # 交換 1 回の時刻ずれ δt は面積 2δt の細いパルスを足す。独立なので 2 乗和。
                x = 2 * f * self.tau
                shape = np.ones_like(f) if self.tau == 0 else np.where(
                    np.abs(x - 1) < 1e-9, pi / 4, np.cos(pi * x / 2) / (1 - x**2 + 1e-300))
                w += 4 * self.n * self.jitter**2 * shape**2
            self._cache[key] = w
        return f, self._cache[key]

    def release(self):
        """窓関数の配列（約 8 MB）を手放す。"""
        self._cache = {k: v for k, v in self._cache.items() if not (isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], int))}

    # ---- 時間領域のモーメント
    def moments(self, fy, fz=None, bias=0.0):
        """感度関数 g = (fy(θ)+bias, fz(θ)) の ∫g, ∫g(t−T/2), ∫|g|² を返す。"""
        key = ("m", fy, fz, bias)
        if key in self._cache:
            return self._cache[key]
        t0, t1 = self.t[:-1], self.t[1:]
        hold = ~self.ramp & (t1 > t0)
        m0, m1, m2 = np.zeros(2), np.zeros(2), 0.0
        first = ((t1 - self.T / 2) ** 2 - (t0 - self.T / 2) ** 2) / 2
        vals = [fy(self.th[:-1]) + bias, fz(self.th[:-1]) if fz else None]
        x, w = leggauss(48)
        tt = (t0[self.ramp, None] + t1[self.ramp, None]) / 2 + (t1 - t0)[self.ramp, None] / 2 * x
        wt = (t1 - t0)[self.ramp, None] / 2 * w
        ang = self.th[:-1][self.ramp, None] + self.rate[self.ramp, None] * (tt - t0[self.ramp, None])
        for ax, f in enumerate((fy, fz)):
            if f is None:
                continue
            hv = _snap(vals[ax][hold])
            m0[ax] = np.sum(hv * (t1 - t0)[hold])
            m1[ax] = np.sum(hv * first[hold])
            m2 += np.sum(hv**2 * (t1 - t0)[hold])
            g = f(ang) + (bias if ax == 0 else 0.0)
            m0[ax] += np.sum(wt * g)
            m1[ax] += np.sum(wt * g * (tt - self.T / 2))
            m2 += np.sum(wt * g**2)
        self._cache[key] = (m0, m1, m2)
        return self._cache[key]

    def s_moments(self):
        """加速度に対する感度関数のモーメント。"""
        return self.moments(np.cos, np.sin if self.mode == "rotate" else None, self.eps / 2)

    def g_moments(self, cfg):
        """CP の横ずれに対する感度関数 κ(枝の間隔)/κ(L) のモーメント。"""
        slope = 1 - 9 * cfg.L**2 / (cfg.d**2 + cfg.L**2)     # d ln κ / d ln L
        bias = self.eps / 2 * slope
        if self.mode == "rotate":
            return self.moments(np.cos, np.sin, bias)
        key = ("g", cfg)
        if key not in self._cache:
            k0 = cfg.kappa()
            self._cache[key] = lambda th: cfg.kappa(cfg.L * np.cos(th)) / k0
        return self.moments(self._cache[key], None, bias)

    def dp_integrals(self, cfg):
        """∫a dt と ∫u dt。"""
        if self.mode == "rotate" or self.ramp_time == 0:
            return cfg.a * self.T, cfg.u * self.T
        x, w = leggauss(200)
        sep = cfg.L * np.cos(pi / 4 * (x + 1))          # 1/4 回転ぶんの平均（|cos θ| について対称）
        a_ramp = np.sum(w * dp_a(sep)) / 2
        u_ramp = np.sum(w * dp_u(cfg.d, sep)) / 2
        hold = self.T - self.ramp_time
        return cfg.a * hold + a_ramp * self.ramp_time, cfg.u * hold + u_ramp * self.ramp_time


def make_sequence(n, tau=0.0, mode="cross", kind="cpmg", T=T_HOLD, turns="uni", edge=False,
                  eps=0.0, jitter=0.0, centers=None):
    """n 回の交換を並べた時刻表を作る。

    kind:  "cpmg"（等間隔）か "udd"（Uhrig の時刻）。centers を渡せばその時刻を使う。
    turns: 回転方式での回す向き。"uni" は同じ向きに回し続ける。"windunwind" は 1 回転ごとに逆回転。
           ±1 の配列も可。すれ違い方式では結果に影響しない。
    edge:  True なら最初と最後に 1/4 回転（時間 tau/2）を入れる。すれ違い方式では
           枝を開く・閉じる動作に相当し、回転方式では横向きから始めて横向きで終わる。
    """
    if centers is None:
        centers = np.array([]) if n == 0 else (cpmg_times(n, T) if kind == "cpmg" else udd_times(n, T))
    centers = np.asarray(centers, float)
    n = len(centers)
    if isinstance(turns, str):
        base = {"uni": [1], "windunwind": [1, 1, -1, -1]}[turns]
        dirs = np.resize(np.array(base, float), max(n, 1))
    else:
        dirs = np.asarray(turns, float)
    use_edge = edge and tau > 0
    theta = -dirs[0] * pi / 2 if use_edge else 0.0
    t, th = [0.0], [theta]
    if use_edge:
        theta = 0.0
        t.append(tau / 2); th.append(theta)
    for k, c in enumerate(centers):
        t.append(c - tau / 2); th.append(theta)
        theta += dirs[k] * pi
        t.append(c + tau / 2); th.append(theta)
    if use_edge:
        t.append(T - tau / 2); th.append(theta)
        theta += dirs[n - 1] * pi / 2 if n else dirs[0] * pi / 2
    t.append(T); th.append(theta)
    name = "交換なし" if n == 0 else f"{kind.upper()}-{n}"
    return Sequence(np.array(t), np.array(th), mode, n, tau, eps, jitter, name)


# ---------------------------------------------------------------- 雑音
@dataclass(frozen=True)
class Vibration:
    """装置の（非重力）加速度雑音。ASD は f_ref で a_ref、それより上で f^(−slope) で下がる。

    S_a(f) = 2 a_ref² / [1 + (f/f_ref)^(2 slope)] + a_white²
    両粒子に共通に働くと仮定する（γ_vib = c_vib）。
    """
    a_ref: float = 4e-10
    f_ref: float = 0.1
    slope: float = 4.0
    a_white: float = 0.0

    def colored(self, f):
        return 2 * self.a_ref**2 / (1 + (np.asarray(f) / self.f_ref) ** (2 * self.slope))

    def asd(self, f):
        return np.sqrt(self.colored(f) + self.a_white**2)


@dataclass(frozen=True)
class Offsets:
    """粒子 B の粒子 A に対する相対横ずれ（重ね合わせ方向の成分）。各軸で独立・同じ大きさ。"""
    static: float = 0.0     # 試行ごとに引き直す静的なずれの標準偏差（m）
    drift: float = 0.0      # 試行ごとに引き直す一定速度ドリフトの標準偏差（m/s）
    white: float = 0.0      # 白色の相対位置雑音 ASD（m/√Hz）


@dataclass(frozen=True)
class Floor:
    """経路交換では消せない白色の環境雑音（電磁場・熱放射・残留気体など）の率。
    基準環境 (0.030, 0.015) から振動の割当 0.010 を引いた残りとして置いた仮定値。
    """
    gamma: float = 0.020
    c: float = 0.005

    def scaled(self, cfg):
        """枝の間隔に比例する結合を仮定して L² で換算。c は旧資料と同じく 10 μm ごとに半減。"""
        s = (cfg.L / L_REF) ** 2
        return self.gamma * s, self.c * s * 2.0 ** (-(cfg.d - D_REF) / 10e-6)


def vib_variance(seq, vib, cfg=Config()):
    """振動による 1 粒子の経路位相の分散（rad²）。両粒子で同じ値・同じ符号。"""
    key = ("vib", vib)
    if key not in seq._cache:
        f, w = seq.window()
        s = vib.colored(f) * w
        colored = (np.sum(s) - (s[0] + s[-1]) / 2) * (f[1] - f[0])      # 台形則
        seq._cache[key] = colored + vib.a_white**2 * seq.s_moments()[2] / 2   # 白色ぶんはパーセバルの等式
    return cfg.coupling**2 * seq._cache[key]


def window_quantiles(seq, levels=(0.01, 0.5)):
    """感度の窓関数の面積が全体の levels 割に達する周波数（Hz）。"""
    f, w = seq.window()
    cum = np.cumsum(w) * (f[1] - f[0])
    total = seq.s_moments()[2] / 2
    return [float(f[min(np.searchsorted(cum, q * total), len(f) - 1)]) for q in levels]


def offset_variance(seq, off, cfg=Config()):
    """CP の非対称項による 01–10 位相（= φA − φB）の分散（rad²）。"""
    m0, m1, m2 = seq.g_moments(cfg)
    return cfg.kappa() ** 2 * (off.static**2 * np.sum(m0**2) + off.drift**2 * np.sum(m1**2)
                               + off.white**2 * m2 / 2)


# ---------------------------------------------------------------- 検定
def yy_xx(p, m):
    return (np.exp(-m) - np.exp(-p)) / 2, (np.exp(-m) + np.exp(-p)) / 2


def calibration_limit(t=T_HOLD, bound=RATE_CAP, reserve=RESERVE):
    """校正 A で合格となる位相和の標本分散の上限（rad²）。"""
    n = N_CAL["gaussian"]
    return 8 * t * (bound - reserve) * chi2.ppf(ALPHA_CAL, n - 1) / (n - 1)


def pass_probability(sum_variance, t=T_HOLD, bound=RATE_CAP, reserve=RESERVE):
    n = N_CAL["gaussian"]
    if sum_variance <= 0:
        return 1.0
    return float(chi2.cdf((n - 1) * calibration_limit(t, bound, reserve) / sum_variance, n - 1))


def signal_power(yy, n=N_SIGNAL, t=T_HOLD, bound=RATE_CAP):
    k = cutoff(n, envelope(t, bound), ALPHA_TEST)
    return float(binom.sf(k - 1, n, (1 + yy) / 2)), k


def shots_for(yy, p_pass, target=0.90, t=T_HOLD, bound=RATE_CAP, max_n=200000):
    """総合検出力 target に必要な本測定の回数（校正は 1,000 区間のまま）。"""
    null = envelope(t, bound)
    if yy <= null or p_pass < target:
        return None
    p0, p1 = (1 + null) / 2, (1 + yy) / 2
    start = 1
    while start <= max_n:
        n = np.arange(start, min(2 * start + 127, max_n + 1))
        k = binom.isf(ALPHA_TEST, n, p0).astype(int) + 1
        ok = np.flatnonzero((binom.sf(k - 1, n, p0) <= ALPHA_TEST) & (p_pass * binom.sf(k - 1, n, p1) >= target))
        if ok.size:
            return int(n[ok[0]])
        start = int(n[-1]) + 1
    return None


def evaluate(seq, cfg=Config(), vib=None, off=Offsets(), floor=Floor(), bound=RATE_CAP, shots=True):
    """1 条件の予測。環境の率は時間平均の有効値（s⁻¹）。shots=False なら必要試行数を省く。"""
    t = seq.T
    v_vib = vib_variance(seq, vib, cfg) if vib is not None else 0.0
    v_off = offset_variance(seq, off, cfg)
    gw, cw = floor.scaled(cfg)
    m2 = seq.s_moments()[2] / t                 # 白色フロアは ∫|s|² に比例
    p_env = 2 * t * (gw + cw) * m2 + 2 * v_vib
    m_env = 2 * t * (gw - cw) * m2 + v_off / 2
    ia, iu = seq.dp_integrals(cfg)
    p_dp, m_dp = 2 * (ia + iu), 2 * (ia - iu)
    yy_env, _ = yy_xx(p_env, m_env)
    yy_dp, xx_dp = yy_xx(p_env + p_dp, m_env + m_dp)
    yy_dp_clean, _ = yy_xx(p_dp, m_dp)
    p_tot, m_tot = p_env + p_dp, m_env + m_dp
    c_env = (p_env - m_env) / (4 * t)
    # 対称な ZZ 相互作用の強さに関係なくもつれが残らない十分条件（指数が大きいと inf になるが判定は正しい）
    with np.errstate(over="ignore"):
        margin = float(np.sinh(m_tot / 2) * np.sinh(p_tot / 2))
    p_pass = pass_probability(2 * p_env, t, bound)
    p_sig, k = signal_power(yy_dp, t=t, bound=bound)
    return dict(
        seq=seq.label, mode=seq.mode, n_exchange=seq.n, tau_s=seq.tau,
        c_vib=v_vib / (2 * t), gamma_off=v_off / (8 * t),
        gamma_env=(p_env + m_env) / (4 * t), c_env=c_env, sum_variance_rad2=2 * p_env,
        yy_env=float(yy_env), yy_env_max=envelope(t, bound),
        dp_a_mean=ia / t, dp_u_mean=iu / t, yy_dp_no_env=float(yy_dp_clean),
        yy_dp=float(yy_dp), xx_dp=float(xx_dp), gap=float(yy_dp) - envelope(t, bound),
        bound_ok=bool(c_env <= bound),
        entanglement_free=margin >= 1, separability_margin=margin,
        pass_probability=p_pass, signal_power=p_sig, power=p_pass * p_sig, cutoff=k,
        shots_for_90=shots_for(float(yy_dp), p_pass, t=t, bound=bound) if shots else None,
    )


def white_equivalent_asd(c_target, cfg=Config()):
    """白色の共通加速度雑音が相関率 c_target を作る ASD。c = (mL/ħ)² S_a / 4。"""
    return 2 * sqrt(c_target) / cfg.coupling
