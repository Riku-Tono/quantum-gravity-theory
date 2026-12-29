"""校正精度 0.00018 s⁻¹ を満たす装置条件のモデル。

単位: 長さ μm、時間 s、率 s⁻¹、位相 rad。物理と推定は sigma_zero（Codex）をそのまま読み込み、
環境の相関率を雑音源ごとに分けて「校正値と本測定時の真値の差」を計算する層だけを足した。
雑音の大きさとスペクトルは設計上の仮定で、実機の測定値ではない。

記号
    P = Var(φA+φB)/2 = 2T(g+b),  M = Var(φA−φB)/2 = 2T(g−b)   （環境だけ）
    eP = P校正 − P真,  eM = M校正 − M真
    Z = exp(−2Ta + (eM+eP)/2) · sinh(2Tu + (eM−eP)/2)
    つまり校正のずれは u を (eM−eP)/4T だけずらして見せる。これを δu と書く（log9 の δc と同じ向き）。
"""
import importlib.util
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "sigma_zero"))
import physics as ph      # noqa: E402
import estimate as est    # noqa: E402

T = ph.T
A, B = 5.5, 7.75
POINTS = {"A": (A, (18.5, 21.0)), "B": (B, (18.75, 21.0))}
PLAN = {"A": (450000, 5000), "B": (1200000, 20000)}     # 本測定の合計、校正区間 / 地点（log7 の表）
TOL = 0.1                 # σ の許容誤差（μm）= 1%
TARGET = 0.95
DC_REF = 1.8e-4           # log9 の設計目標（s⁻¹）

# path_exchange の UDD-64・すれ違い 1 ms・f⁻⁴ から求めた L = 10 μm の振動相関率
#   c_vib = 倍率² × (V0 + VA·ε + VB·ε² + VJ·j²)      （test_spec.py で元のモデルと照合）
V0, VA, VB, VJ = 0.0027838767449913167, 140.87983425596235, 13732196324.601112, 755888683018.4332
FLOOR_G, FLOOR_C = 0.020, 0.005


def load(name, path):
    """同じ名前の model.py が 2 つあるので、別名で読み込む。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class Hardware:
    """装置の状態。既定値は sigma_zero の基準。"""
    jitter: float = 1e-8      # 交換時刻ずれの標準偏差（s）
    white: float = 0.10       # 2 粒子の相対位置の白色雑音（pm/√Hz、片側）
    eps: float = 1e-7         # 交換前後の枝の間隔の相対非対称
    vib: float = 1.0          # 加速度 ASD の倍率（1 = 0.1 Hz で 4e-10 m/s²/√Hz、上は f⁻⁴）
    floor: float = 1.0        # 交換で消えない白色フロアの率の倍率

    def scaled(self, **factor):
        return replace(self, **{k: getattr(self, k) * v for k, v in factor.items()})


BASE = Hardware()
CHANNELS = ("floor", "vib", "cp_jitter", "cp_position")
SIGN = dict(floor=1, vib=1, cp_jitter=-1, cp_position=-1)      # 相関率 b への入り方


def vib10(hw=BASE):
    return hw.vib**2 * (V0 + VA * hw.eps + VB * hw.eps**2 + VJ * hw.jitter**2)


def channels(D, L, hw=BASE):
    """雑音源ごとの率。floor_g は局所率、他は相関率 b への寄与の大きさ（符号は SIGN）。"""
    D = np.asarray(D, float)
    env = ph.environment(D, L, white=hw.white, jitter=hw.jitter, epsilon=hw.eps)
    scl = (L / 10) ** 2
    damp = scl * (1 - ph.FRACTION / 2)
    return dict(floor_g=np.broadcast_to(FLOOR_G * damp * hw.floor, D.shape),
                floor=FLOOR_C * damp * 2 ** (-(D - 10) / 10) * hw.floor,
                vib=np.broadcast_to(scl * vib10(hw), D.shape),
                cp_jitter=env["cp_jitter"], cp_position=env["cp_position"], bias=env["bias"])


def pm(D, L, hw=BASE):
    """環境だけの P, M。振動は P にだけ、カシミール項は M にだけ入る。"""
    c = channels(D, L, hw)
    return (2 * T * (c["floor_g"] + c["floor"]) + 4 * T * c["vib"],
            2 * T * (c["floor_g"] - c["floor"]) + 4 * T * (c["cp_jitter"] + c["cp_position"]))


def cal_error(L, ds, true=BASE, cal=BASE, dD=0.0):
    """校正値 − 本測定時の真値。dD は校正時に D がずれていた量。"""
    ds = np.asarray(ds, float)
    pt, mt = pm(ds, L, true)
    pc, mc = pm(ds + dD, L, cal)
    return pc - pt, mc - mt


# ---------------------------------------------------------------- 統計誤差なしの応答
def z_corrected(L, ds, eP=0.0, eM=0.0, sigma=10.0, shift=0.0):
    a, u = ph.rates(np.asarray(ds, float) + shift, L, sigma)
    return np.exp(-2 * T * a + (np.asarray(eM) + eP) / 2) * np.sinh(2 * T * u + (np.asarray(eM) - eP) / 2)


def sigma_hat(L, ds, eP=0.0, eM=0.0, sigma=10.0):
    return float(est.invert_scores(z_corrected(L, ds, eP, eM, sigma), L, tuple(ds)))


def du_to_errors(du):
    """u の見かけのずれ δu を、P と M に半分ずつ振った校正誤差に直す。"""
    du = np.asarray(du, float)
    return -2 * T * du, 2 * T * du


def response(key, h=1e-5):
    """∂σ̂/∂δu（左, 右）と ∂σ̂/∂eP, ∂σ̂/∂eM。単位は μm·s と μm/rad²。"""
    L, ds = POINTS[key]
    out = {}
    for name, make in (("du", du_to_errors), ("eP", lambda x: (x, 0 * x)), ("eM", lambda x: (0 * x, x))):
        k = []
        for i in range(2):
            step = np.zeros(2)
            step[i] = h
            k.append((sigma_hat(L, ds, *make(step)) - sigma_hat(L, ds, *make(-step))) / (2 * h))
        out[name] = np.array(k)
    return out


def bias(key, true=BASE, cal=BASE, dD=0.0, phase=0.0):
    """統計誤差なしの σ̂ − 10。phase は平均位相の補正残り（rad、両地点共通か長さ 2）。"""
    L, ds = POINTS[key]
    eP, eM = cal_error(L, ds, true, cal, dD)
    return sigma_hat(L, ds, eP, eM + np.log(np.cos(phase))) - 10.0


def equivalent_dc(key, b):
    """σ̂ の偏り b（μm）を、両地点共通の δc に換算する。"""
    return b / response(key)["du"].sum()


# ---------------------------------------------------------------- 模擬実験
def scores(key, total=None, cal=None, eP=0.0, eM=0.0, phase=0.0, reps=100000, seed=0, hw=BASE,
           sigma=10.0, shift=0.0):
    """est.simulate と同じ手順で、校正の期待値を地点ごと・反復ごとにずらせるようにしたもの。

    本測定時の真値は hw で決まる。校正はその真値に eP, eM を足した値のまわりでカイ二乗に従う。
    eP, eM の形は (2,) か (reps, 2)。phase は平均位相の補正残りで、本測定の XX+YY に cos を掛ける。
    shift は DP の項だけを評価する距離のずれ（移動なしの対照用）。
    戻り値は補正済みの相関 Ẑ（reps, 2）。
    """
    L, ds = POINTS[key]
    total, cal = total or PLAN[key][0], cal or PLAN[key][1]
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    P, M = pm(ds, L, hw)
    a, u = ph.rates(np.asarray(ds) + shift, L, sigma)
    low, high = np.exp(-M - 2 * T * (a - u)) * np.cos(phase), np.exp(-P - 2 * T * (a + u))
    target = np.stack([np.broadcast_to(P + eP, (reps, 2)), np.broadcast_to(M + eM, (reps, 2))])
    if np.ndim(eP) < 2 and np.ndim(eM) < 2 and (target <= 0).any():
        raise ValueError("校正の期待値が負になる")
    # 乱数で引いた誤差の裾では線形化した値が負になりうる。分散は負にならないので 0 の手前で止める
    target = np.maximum(target, 1e-9)
    phat, mhat = rng.chisquare(cal - 1, size=(2, reps, 2)) / (cal - 1) * target
    mu, top = ph.score((low - high) / 2, (low + high) / 2, phat, mhat)
    n = total // 2
    k = rng.binomial(n, (1 + mu) / 2)
    return np.exp(top) * (2 * k / n - 1)


def campaign(key, **kw):
    """σ̂ の配列（推定不能は nan）。"""
    L, ds = POINTS[key]
    return est.invert_scores(scores(key, **kw), L, tuple(ds))


def draw_errors(key, sd, reps, rng, hw=BASE, shared=None):
    """装置誤差の標準偏差 sd（辞書）から、校正誤差 eP, eM と位相の補正残りを反復ごとに引く。

    vib, jitter, white は振幅の相対誤差（率には 2 乗で効く）、floor は率の相対誤差。
    phase は平均位相の補正残り（rad、地点ごとに独立）、dD は校正時の D のずれ（μm、地点ごとに独立）。
    shared に標準正規乱数（reps, 1）の辞書を渡すと、その 4 項目は別の配置と同じ相対誤差になる。
    振動の漏れが時刻ずれに依る 2 次の項は省く（基準で振動全体の 2.5%）。
    """
    L, ds = POINTS[key]
    ds = np.asarray(ds, float)
    c = channels(ds, L, hw)
    unit = lambda name: shared[name] if shared is not None else rng.standard_normal((reps, 1))
    amp = lambda name: (1 + sd.get(name, 0.0) * unit(name)) ** 2 - 1
    rv, rj, rw = amp("vib"), amp("jitter"), amp("white")
    rf = np.maximum(sd.get("floor", 0.0) * unit("floor"), -0.95)
    eP = 2 * T * rf * (c["floor_g"] + c["floor"]) + 4 * T * rv * c["vib"]
    eM = 2 * T * rf * (c["floor_g"] - c["floor"]) + 4 * T * (rj * c["cp_jitter"] + rw * c["cp_position"])
    h = 1e-4
    up, dn = pm(ds + h, L, hw), pm(ds - h, L, hw)
    dD = rng.normal(0, sd.get("dD", 0.0), (reps, 2))
    eP = eP + (up[0] - dn[0]) / (2 * h) * dD
    eM = eM + (up[1] - dn[1]) / (2 * h) * dD
    return eP, eM, rng.normal(0, sd.get("phase", 0.0), (reps, 2))


def within(s, tol=TOL, sigma=10.0):
    """誤差が tol 以内の割合。推定不能は失敗に数える。"""
    return float((np.abs(s - sigma) <= tol).mean())


def normal_within(b, sd, tol=TOL):
    return norm.cdf((tol - b) / sd) - norm.cdf((-tol - b) / sd)


def bias_limit(sd, target=TARGET, tol=TOL):
    """決定論的な偏りの上限（μm）。sd は統計誤差。"""
    if normal_within(0.0, sd, tol) < target:
        return 0.0
    return brentq(lambda b: normal_within(b, sd, tol) - target, 0.0, tol)


def random_limit(sd, target=TARGET, tol=TOL):
    """キャンペーンごとに引き直す正規の系統誤差の標準偏差の上限（μm）。"""
    total = tol / norm.ppf((1 + target) / 2)
    return float(np.sqrt(max(total**2 - sd**2, 0.0)))


# ---------------------------------------------------------------- 1 項目ずつの許容幅
def solve(fn, limit, hi):
    """|fn(x)| = limit となる最小の |x| を、正負それぞれ返す。届かなければ None。"""
    out = []
    for sign in (1, -1):
        # 零点を挟まなくなった（推定不能）場合も超過として扱う
        f = lambda x: float(np.nan_to_num(abs(fn(sign * x)), nan=np.inf)) - limit
        grid = np.geomspace(hi * 1e-5, hi, 160)
        idx = np.flatnonzero(np.array([f(x) for x in grid]) > 0)
        if not idx.size or idx[0] == 0 or not np.isfinite(f(grid[idx[0]])):
            out.append(None if not idx.size or idx[0] == 0 else sign * float(grid[idx[0]]))
        else:
            out.append(sign * brentq(f, grid[idx[0] - 1], grid[idx[0]]))
    return out


def tolerance(key, name, limit, true=BASE):
    """校正時の装置値が本測定時から相対 x ずれていたとき、|σ̂−10| = limit になる x。"""
    if name == "phase":
        return solve(lambda x: bias(key, true, true, phase=abs(x)), limit, 1.5)[0]
    if name == "dD":
        return solve(lambda x: bias(key, true, true, dD=x), limit, 1.0)
    return solve(lambda x: bias(key, true, true.scaled(**{name: 1 + x})), limit, 0.9)


def channel_weight(key, hw=BASE):
    """各雑音源の相関率が相対 ρ ずれて校正されたときの σ̂ の偏り（μm / ρ）。線形応答。"""
    L, ds = POINTS[key]
    c, r = channels(ds, L, hw), response(key)
    kP, kM = r["eP"], r["eM"]
    return dict(floor=float(2 * T * (kP @ (c["floor_g"] + c["floor"]) + kM @ (c["floor_g"] - c["floor"]))),
                vib=float(4 * T * kP @ c["vib"]),
                cp_jitter=float(4 * T * kM @ c["cp_jitter"]),
                cp_position=float(4 * T * kM @ c["cp_position"]))


def separability(key, hw=BASE, sigma=10.0):
    """測定時に分離可能である十分条件の余裕 sinh(p/2) sinh(m/2)。1 以上で成立。"""
    L, ds = POINTS[key]
    P, M = pm(ds, L, hw)
    a, u = ph.rates(np.asarray(ds), L, sigma)
    return np.sinh((P + 2 * T * (a + u)) / 2) * np.sinh((M + 2 * T * (a - u)) / 2)


def phase_tracking_shots(key, dphi, hw=BASE, sigma=10.0):
    """平均の差位相を本測定の XY − YX から標準偏差 dphi で読むのに要る回数（地点ごと）。

    E[XY − YX] = −exp(−m) sin δφ、XY と YX を半分ずつ測ると分散は 4/n。
    """
    L, ds = POINTS[key]
    _, M = pm(ds, L, hw)
    a, u = ph.rates(np.asarray(ds), L, sigma)
    return 4 / (np.exp(-(M + 2 * T * (a - u))) * dphi) ** 2


# ---------------------------------------------------------------- 校正の統計
def cal_stat(key, m, hw=BASE):
    """m 区間の標本分散から決めた相関率の標準偏差（地点ごと、s⁻¹）。"""
    L, ds = POINTS[key]
    P, M = pm(ds, L, hw)
    return np.sqrt(2 / (m - 1)) * np.hypot(P, M) / (4 * T)


def interferometer_stat(L, D, n, hw=BASE, sigma=10.0):
    """干渉計の 2 値出力だけで b+u を決めるときの標準偏差（s⁻¹）。YY と XX に n/2 回ずつ。

    (XX−YY)/(XX+YY) = exp(−4T(b+u)) を使うので、P と M の校正は要らない。
    """
    D = np.asarray(D, float)
    P, M = pm(D, L, hw)
    a, u = ph.rates(D, L, sigma)
    p, m_ = P + 2 * T * (a + u), M + 2 * T * (a - u)
    yy, xx = (np.exp(-m_) - np.exp(-p)) / 2, (np.exp(-m_) + np.exp(-p)) / 2
    vy, vx = (1 - yy**2) / (n / 2), (1 - xx**2) / (n / 2)
    var = vx * (np.exp(p) - np.exp(m_)) ** 2 + vy * (np.exp(p) + np.exp(m_)) ** 2
    return np.sqrt(var) / (4 * T)


def newton_u(D, L):
    """D ≫ σ での DP 交差率。σ に依らないニュートン型の尾（交換中の平均を含む）。"""
    ell, w = ph.quadrature(L)
    D = np.asarray(D, float)[..., None]
    return ph.K * ((1 / D - (1 / (D - ell) + 1 / (D + ell)) / 2) @ w)


def drift_sd(rate_per_rtday, days, cycles):
    """ランダムウォークする量を、校正→本測定の順に cycles 回はさんだときの平均差の標準偏差。

    rate_per_rtday は 1 日あたりの標準偏差。各周期の差は独立で分散 Dτ/3。
    """
    return rate_per_rtday * np.sqrt(days / 3) / cycles
