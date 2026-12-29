"""物理起源で分けた白色フロアを、calibration_spec の推定手順に入れる層。長さ μm、率 s⁻¹。

白色フロアを 4 種類に分ける。どれも経路交換では消えない。
    gas     1 粒子に当たって経路を区別する事象（残留気体、迷光）。率は L に依らず、2 粒子で独立。
    local   粒子ごとに独立な長波長の反跳（熱放射の放出・吸収）。率は L²、2 粒子で独立。
    common  2 粒子に共通に働く遠方からの力の雑音（電場・磁場・白色の加速度）。率は L²、c = 相関係数 × γ、D に依らない。
    temp    周囲温度（K）。熱光子の散乱を sources.py から足す。率は L²、相関係数は D と温度で決まる。
legacy はこれまでの仮置き（γ = 0.020、c = 0.005 s⁻¹、L² 換算、c は D 10 μm ごとに半減）の倍率。
"""
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "calibration_spec"))
sys.path.insert(0, str(HERE))
import spec as cs          # noqa: E402
import sources as src      # noqa: E402

ph, est, T = cs.ph, cs.est, cs.T
POINTS, PLAN, BASE = cs.POINTS, cs.PLAN, cs.BASE
UM = 1e-6


@dataclass(frozen=True)
class Floor:
    gas: float = 0.0          # 衝突率（s⁻¹）
    local: float = 0.0        # L = 10 μm での率
    common: float = 0.0       # L = 10 μm での率
    coherence: float = 1.0    # common の 2 粒子間の相関係数（−1 から 1）
    temp: float = 0.0         # 周囲温度（K）。0 なら散乱を入れない
    legacy: float = 0.0

    def scaled(self, **factor):
        return replace(self, **{k: getattr(self, k) * v for k, v in factor.items()})


LEGACY = Floor(legacy=1.0)


def damp(L):
    """L² 型の雑音の換算。すれ違いの間は枝の間隔が L cos θ になるので、その 2 乗の時間平均を掛ける。"""
    return (L / 10) ** 2 * (1 - ph.FRACTION / 2)


@lru_cache(None)
def scatter10(temp):
    """熱光子の散乱の率（L = 10 μm）。"""
    return src.bb_scatter(temp) * (10 * UM) ** 2


@lru_cache(None)
def _coherence(distance, temp):
    return src.bb_coherence(distance * UM, temp)


def scatter_coherence(D, temp):
    return np.array([_coherence(float(d), temp) for d in np.atleast_1d(D)]).reshape(np.shape(D))


def rates(D, L, fl=LEGACY):
    """白色フロアの局所率 g と相関率 c。"""
    D = np.asarray(D, float)
    d = damp(L)
    g = fl.gas + (fl.local + fl.common) * d + fl.legacy * cs.FLOOR_G * d
    c = fl.common * fl.coherence * d + fl.legacy * cs.FLOOR_C * d * 2 ** (-(D - 10) / 10)
    if fl.temp:
        g = g + scatter10(fl.temp) * d
        c = c + scatter10(fl.temp) * d * scatter_coherence(D, fl.temp)
    return g * np.ones(D.shape), c * np.ones(D.shape)


def pm(D, L, fl=LEGACY, hw=BASE):
    """環境だけの P, M。フロア以外（振動とカシミール項）は calibration_spec のまま。"""
    D = np.asarray(D, float)
    ch = cs.channels(D, L, hw)
    g, c = rates(D, L, fl)
    return 2 * T * (g + c) + 4 * T * ch["vib"], 2 * T * (g - c) + 4 * T * (ch["cp_jitter"] + ch["cp_position"])


def bias(key, true, cal, hw=BASE):
    """統計誤差なしの σ̂ − 10。本測定は true のフロア、校正値は cal のフロアで作る。"""
    L, ds = POINTS[key]
    pt, mt = pm(ds, L, true, hw)
    pc, mc = pm(ds, L, cal, hw)
    return cs.sigma_hat(L, ds, pc - pt, mc - mt) - 10.0


def scores(key, true=LEGACY, cal=None, total=None, m=None, reps=100000, seed=0, hw=BASE, sigma=10.0):
    """cs.scores と同じ手順で、フロアを差し替えたもの。戻り値は補正済みの相関 Ẑ（reps, 2）。"""
    L, ds = POINTS[key]
    total, m = total or PLAN[key][0], m or PLAN[key][1]
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    P, M = pm(ds, L, true, hw)
    a, u = ph.rates(np.asarray(ds), L, sigma)
    low, high = np.exp(-M - 2 * T * (a - u)), np.exp(-P - 2 * T * (a + u))
    target = np.stack(pm(ds, L, cal or true, hw))
    phat, mhat = rng.chisquare(m - 1, size=(2, reps, 2)) / (m - 1) * target[:, None, :]
    mu, top = ph.score((low - high) / 2, (low + high) / 2, phat, mhat)
    n = total // 2
    k = rng.binomial(n, (1 + mu) / 2)
    return np.exp(top) * (2 * k / n - 1)


def campaign(key, **kw):
    L, ds = POINTS[key]
    return est.invert_scores(scores(key, **kw), L, tuple(ds))


def separability(key, fl=LEGACY, hw=BASE, sigma=10.0):
    L, ds = POINTS[key]
    P, M = pm(ds, L, fl, hw)
    a, u = ph.rates(np.asarray(ds), L, sigma)
    return np.sinh((P + 2 * T * (a + u)) / 2) * np.sinh((M + 2 * T * (a - u)) / 2)


# ---------------------------------------------------------------- 測定の統計
def dp_self(L):
    """DP の自己率 a（D に依らない）。"""
    return float(ph.rates(1000.0, L)[0])


def single_sd(rate, n, t=T):
    """単粒子の干渉の見え方 exp(−rate·t) を n 回の 2 値出力で読むときの、率の標準偏差。

    平均位相は合わせてあるとする。未知なら 2 つの基底に分けるので、回数はほぼ 2 倍になる。
    """
    v = np.exp(-rate * t)
    return np.sqrt(1 - v**2) / (v * t * np.sqrt(n))


def pair_sd(p, m, n, t=T):
    """2 粒子の XX と YY を n/2 回ずつ測り、(XX−YY)/(XX+YY) = exp(−(p−m)) から
    相関率 (p−m)/4t を決めるときの標準偏差。p, m は DP を含む全体の和と差。"""
    yy, xx = (np.exp(-m) - np.exp(-p)) / 2, (np.exp(-m) + np.exp(-p)) / 2
    vy, vx = (1 - yy**2) / (n / 2), (1 - xx**2) / (n / 2)
    var = vx * (np.exp(p) - np.exp(m)) ** 2 + vy * (np.exp(p) + np.exp(m)) ** 2
    return np.sqrt(var) / (4 * t)


def far_pair(L, fl, hw=BASE, D=1000.0, dp=True):
    """遠方ペア（同じ 2 粒子を D まで離す）の p, m と、そこで見える相関率 c、DP のニュートン型の尾 u。

    カシミール項は消える。c に残るのは振動と、D に依らない共通フロア。dp=False は DP が無い場合。
    """
    g, c = rates(np.array([D]), L, fl)
    vib = (L / 10) ** 2 * cs.vib10(hw)
    g, c = float(g[0]) + vib, float(c[0]) + vib
    a, u = (dp_self(L), float(cs.newton_u(D, L))) if dp else (0.0, 0.0)
    return 2 * T * (g + c + a + u), 2 * T * (g - c + a - u), c, u
