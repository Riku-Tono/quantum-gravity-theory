"""白色フロアの物理起源ごとの位相緩和率。SI 単位（長さ m、圧力 Pa、温度 K）。率は s⁻¹。

規約（environment_bound/README.md と同じ）
    1 粒子の経路位相 φ の分散が 2γt。重ね合わせのコヒーレンスは exp(−γt) で減る。
    2 粒子の位相の共分散が 2ct。γ ≥ |c|。
式は理想化したモデル（一様な誘電体球、等方な熱放射、分子流の気体）で、実機の測定値ではない。
"""
from math import factorial, pi, sqrt

import numpy as np
from scipy.constants import atomic_mass as AMU, c as C, e as E_CHARGE, h as H_PLANCK, hbar, k as KB
from scipy.special import zeta

MASS = 1e-14
DENSITY = 3500.0
RADIUS = (3 * MASS / (4 * pi * DENSITY)) ** (1 / 3)
EPS = 5.7                              # 静的比誘電率（path_exchange と同じ値）
BETA = (EPS - 1) / (EPS + 2)
M_HE, M_H2 = 4.002602 * AMU, 2.01588 * AMU
DEBYE = 2230.0                         # ダイヤモンドのデバイ温度（K）
ATOMS = MASS / (12.011 * AMU)


# ---------------------------------------------------------------- 残留気体
def mean_speed(temp, m=M_HE):
    return sqrt(8 * KB * temp / (pi * m))


def gas_wavelength(temp, m=M_HE):
    """熱的ドブロイ波長 h/√(2π m kT)。"""
    return H_PLANCK / sqrt(2 * pi * m * KB * temp)


def gas_rate(pressure, temp, m=M_HE, shadow=False):
    """衝突率 n v̄ πR²。L ≫ 熱的ドブロイ波長なので、1 回の衝突で経路が区別される（飽和）。

    shadow=True は量子力学の全断面積 2πR²（前方への回折も数える。L ≫ R で効く）。
    """
    return pressure / (KB * temp) * mean_speed(temp, m) * pi * RADIUS**2 * (2 if shadow else 1)


def gas_pressure(rate, temp, m=M_HE, shadow=False):
    return rate / gas_rate(1.0, temp, m, shadow)


def gas_lambda(pressure, temp, m=M_HE):
    """長波長極限の局在化係数 Λ（m⁻² s⁻¹）。鏡面反射で ⟨q²⟩ = 8 m kT、Λ = Γ⟨q²⟩/6ħ²。"""
    return 4 * pi / 3 * m * mean_speed(temp, m) * pressure * RADIUS**2 / hbar**2


def gas_saturation_length(temp, m=M_HE):
    """Λ L² が衝突率に並ぶ L。これより十分大きい L では率が L に依らない。"""
    return sqrt(gas_rate(1.0, temp, m) / gas_lambda(1.0, temp, m))


# ---------------------------------------------------------------- 熱放射
def kth(temp):
    return KB * temp / (hbar * C)


def bb_scatter(temp, beta=BETA, radius=RADIUS):
    """熱光子の散乱の局在化係数 Λ（m⁻² s⁻¹）。レイリー散乱、L と R が熱波長より十分小さいとき。"""
    return factorial(8) * 8 * zeta(9) * C * radius**6 / (9 * pi) * kth(temp) ** 9 * beta**2


def bb_absorb(temp, im, radius=RADIUS):
    """吸収（temp = 周囲）と放出（temp = 粒子の内部）の Λ。im = Im[(ε−1)/(ε+2)]。"""
    return 16 * pi**5 * C * radius**3 / 189 * kth(temp) ** 6 * im


def im_beta(loss_tangent, eps=EPS):
    """損失正接 tan δ から Im[(ε−1)/(ε+2)] = 3 ε tan δ / (ε+2)²（tan δ ≪ 1）。"""
    return 3 * eps * loss_tangent / (eps + 2) ** 2


def temp_for(rate, length, kind, im=None):
    """重ね合わせ幅 length で率 rate になる温度。kind は "scatter" か "absorb"（放出も同じ式）。"""
    lam = rate / length**2
    if kind == "scatter":
        return (lam / bb_scatter(1.0)) ** (1 / 9)
    return (lam / bb_absorb(1.0, im)) ** (1 / 6)


def emit_power(temp, im, radius=RADIUS):
    """内部温度 temp の球の熱放射のパワー（W）。吸収断面積 4π k R³ Im β。"""
    return 4 * hbar * C**2 * radius**3 * im / pi * 24 * zeta(5) * kth(temp) ** 5


def heat_capacity(temp):
    """デバイの T³ 則（J/K）。temp ≲ 200 K で有効。"""
    return 12 * pi**4 / 5 * ATOMS * KB * (temp / DEBYE) ** 3


def cooling_time(start, end, im):
    """放射だけで内部温度が start から end まで下がる時間（s）。dT/dt = −κT²。周囲からの吸収は無視。"""
    kappa = emit_power(1.0, im) / heat_capacity(1.0)
    return (1 / end - 1 / start) / kappa


def _spectrum(power, n=4000, top=80.0):
    """x = ħck/kT の格子と、x^power/(eˣ−1) の重み（台形則）。"""
    x = np.linspace(0, top, n + 1)[1:]
    w = x**power / np.expm1(x) * (x[1] - x[0])
    return x, w


def _angles(n=64):
    """散乱角の余弦 μ と、双極子放射の重み (3/8)(1+μ²)。"""
    mu, w = np.polynomial.legendre.leggauss(n)
    return mu, w * 3 / 8 * (1 + mu**2)


def _orient(a):
    """(3/2)∫μ² cos(aμ) dμ（μ は −1 から 1 の半分）。a → 0 で 1。"""
    a = np.asarray(a, float)
    small = np.abs(a) < 1e-2
    s = np.where(small, 1.0, a)
    exact = 3 * ((s**2 - 2) * np.sin(s) + 2 * s * np.cos(s)) / s**3
    return np.where(small, 1 - 3 * a**2 / 10 + a**4 / 56, exact)


def bb_coherence(distance, temp):
    """散乱による位相雑音の 2 粒子間の相関係数 c/γ。重ね合わせは 2 粒子を結ぶ方向。

    2 粒子からの散乱波は干渉するので、運動量移行 q について ⟨q_x² cos(q_x D)⟩/⟨q_x²⟩ になる。
    """
    x, wx = _spectrum(8)
    mu, wm = _angles()
    q = kth(temp) * x[:, None] * np.sqrt(2 * (1 - mu[None, :]))
    weight = wx[:, None] * wm[None, :] * (1 - mu[None, :])
    return float(np.sum(weight * _orient(q * distance)) / np.sum(weight))


def bb_scatter_exact(length, temp, beta=BETA, radius=RADIUS):
    """幅 length を展開せずに求めた散乱の率（s⁻¹）。∫ 光子流 × 断面積 × ⟨1 − cos(q·L)⟩。"""
    x, wx = _spectrum(6)
    mu, wm = _angles()
    k = kth(temp) * x
    q = k[:, None] * np.sqrt(2 * (1 - mu[None, :])) * length
    loss = 1 - np.sinc(q / pi)
    flux = C / pi**2 * kth(temp) ** 7 * 8 * pi / 3 * radius**6 * beta**2      # c k²/π² × (8π/3)k⁴R⁶β²
    return float(flux * np.sum(wx[:, None] * wm[None, :] * loss))


def bb_absorb_exact(length, temp, im, radius=RADIUS):
    """幅 length を展開せずに求めた吸収・放出の率（s⁻¹）。"""
    x, wx = _spectrum(3)
    k = kth(temp) * x
    loss = 1 - np.sinc(k * length / pi)
    return float(C / pi**2 * kth(temp) ** 4 * 4 * pi * radius**3 * im * np.sum(wx * loss))


# ---------------------------------------------------------------- 共通の力の雑音
def accel_rate(length, asd, mass=MASS):
    """白色の加速度雑音（片側 ASD、m/s²/√Hz）が作る率。γ = (mL/ħ)² S_a / 4。"""
    return (mass * length / hbar) ** 2 * asd**2 / 4


def accel_asd(rate, length, mass=MASS):
    return 2 * sqrt(rate) * hbar / (mass * length)


def charge_rate(length, charge, field_asd):
    """電荷 charge（C）に白色の電場雑音（V/m/√Hz）が働くときの率。双極子は charge → p、電場 → 勾配。"""
    return (charge * length / hbar) ** 2 * field_asd**2 / 4


def field_asd(rate, length, charge=E_CHARGE):
    return 2 * sqrt(rate) * hbar / (charge * length)


def johnson_voltage(resistance, temp):
    """抵抗の熱雑音電圧（V/√Hz、片側）。"""
    return sqrt(4 * KB * temp * resistance)


def stray_intensity(rate, wavelength=1.55e-6, efficiency=2.0):
    """迷光の散乱が rate になる強度（W/m²）。波長 < L なので光子 1 個の散乱で経路が区別される。

    散乱断面積は efficiency × πR²（ミー領域の目安）と置く。
    """
    return rate * H_PLANCK * C / wavelength / (efficiency * pi * RADIUS**2)
