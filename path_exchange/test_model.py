"""model.py の回帰テスト。入力はすべて仮定値で、実験的な主張の根拠にはならない。"""
from math import pi
import sys
import unittest
from pathlib import Path

import numpy as np

import model as m

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "environment_bound"))
import study  # noqa: E402

BASE = m.Config()
REF = m.Floor(0.030, 0.015)


def cpmg_window(n, f, t=m.T_HOLD):
    """瞬時交換の CPMG の |s̃(f)|²（閉じた式）。"""
    w = 2 * pi * f
    edge = np.sin(w * t / 2) ** 2 if n % 2 == 0 else np.cos(w * t / 2) ** 2
    return 16 * np.sin(w * t / (4 * n)) ** 4 * edge / (w**2 * np.cos(w * t / (2 * n)) ** 2)


class Check(unittest.TestCase):
    def test_reference_is_reproduced(self):
        """交換なし・白色雑音なら前回の基準値に一致する。"""
        r = m.evaluate(m.make_sequence(0), floor=REF)
        y, x = study.dp(5.0)
        self.assertAlmostEqual(r["yy_dp"], y, places=13)
        self.assertAlmostEqual(r["xx_dp"], x, places=13)
        self.assertAlmostEqual(BASE.a, study.A, places=13)
        self.assertAlmostEqual(BASE.u, study.u(10.0), places=13)
        self.assertEqual(r["cutoff"], 1394)
        self.assertAlmostEqual(r["power"], 0.9032543144652557, places=10)
        self.assertEqual(r["shots_for_90"], 2140)

    def test_previous_casimir_table(self):
        """静的な上下ずれの表（前回の資料）。"""
        want = {0.05: (0.8749, 2352), 0.10: (0.7585, 3225), 0.15: (0.4920, 6019), 0.20: (0.1669, 22215)}
        for pm, (power, shots) in want.items():
            r = m.evaluate(m.make_sequence(0), off=m.Offsets(static=pm * 1e-12), floor=REF)
            self.assertAlmostEqual(r["power"], power, places=4)
            self.assertEqual(r["shots_for_90"], shots)

    def test_white_noise_is_not_reduced(self):
        """白色の加速度雑音は瞬時交換を何回入れても同じ（パーセバルの等式）。"""
        vib = m.Vibration(a_ref=0.0, a_white=m.white_equivalent_asd(0.010))
        for n, kind in ((0, "cpmg"), (1, "cpmg"), (7, "cpmg"), (64, "udd")):
            s = m.make_sequence(n, 0.0, "cross", kind)
            self.assertAlmostEqual(m.vib_variance(s, vib) / (2 * s.T), 0.010, places=12)
        # 回転方式は交換に時間がかかっても |s| = 1 のまま
        s = m.make_sequence(8, 0.2, "rotate", "cpmg")
        self.assertAlmostEqual(m.vib_variance(s, vib) / (2 * s.T), 0.010, places=12)

    def test_window_matches_closed_form(self):
        for n in (1, 2, 5, 16):
            s = m.make_sequence(n, 0.0, "cross", "cpmg")
            f, w = s.window()
            # 閉じた式は通過帯の中心で 0/0 になるので、その近くは比べない
            pick = (f > 0) & (f < 40) & (np.abs(np.cos(pi * f * s.T / n)) > 0.05)
            exact = cpmg_window(n, f[pick])
            # 交換の時刻が格子の途中にあるセルでは、振幅に 2πf·dt²/4 程度の誤差が残る（N=5 で 1e-4）。
            # 低周波側の残りに換算すると 1e-7 s⁻¹ 未満で、0.001 s⁻¹ 単位の判定には影響しない。
            self.assertLess(np.max(np.abs(w[pick] - exact) / (exact + 1e-9 * s.T**2)), 3e-4)
            self.assertGreater(pick.sum(), 5000)

    def test_balance_and_moments(self):
        for kind in ("cpmg", "udd"):
            for n in (2, 8, 64):
                for mode in ("cross", "rotate"):
                    s = m.make_sequence(n, 1e-3, mode, kind, turns="windunwind")
                    m0, m1, _ = s.s_moments()
                    self.assertLess(abs(m0[0]), 1e-13)          # DC 応答なし
                    self.assertLess(abs(m1[0]), 1e-13)          # 偶数回なら一定ドリフトも消える
        # 奇数回の CPMG は一定ドリフトが残る
        self.assertGreater(abs(m.make_sequence(3, 0.0, "cross", "cpmg").s_moments()[1][0]), 0.5)

    def test_dp_is_untouched_by_rotation(self):
        s = m.make_sequence(64, 2e-3, "rotate", "udd", turns="windunwind")
        ia, iu = s.dp_integrals(BASE)
        self.assertAlmostEqual(ia, BASE.a * s.T, places=14)
        self.assertAlmostEqual(iu, BASE.u * s.T, places=14)
        # すれ違い方式は交換中だけ率が下がる
        ia, iu = m.make_sequence(64, 2e-3, "cross", "udd").dp_integrals(BASE)
        self.assertLess(ia, BASE.a * s.T)
        self.assertLess(iu, BASE.u * s.T)
        self.assertGreater(ia, 0.98 * BASE.a * s.T)

    def test_static_offset_cancels(self):
        off = m.Offsets(static=1e-7)
        for mode in ("cross", "rotate"):
            s = m.make_sequence(64, 1e-3, mode, "udd", turns="windunwind")
            self.assertLess(m.offset_variance(s, off, BASE), 1e-12)
        self.assertGreater(m.offset_variance(m.make_sequence(0), m.Offsets(static=1e-13), BASE), 0.08)

    def test_environment_never_exceeds_envelope(self):
        """環境だけの YY は、相関率の上限から決まる包絡線を超えない。"""
        rng = np.random.default_rng(1)
        s = m.make_sequence(16, 1e-3, "cross", "udd")
        for _ in range(40):
            vib = m.Vibration(a_ref=10 ** rng.uniform(-11, -8), slope=rng.uniform(2, 6))
            off = m.Offsets(white=10 ** rng.uniform(-14, -12))
            floor = m.Floor(rng.uniform(0.0, 0.05), 0.0)
            floor = m.Floor(floor.gamma, rng.uniform(-1, 1) * floor.gamma)
            r = m.evaluate(s, BASE, vib, off, floor)
            self.assertLessEqual(r["yy_env"], m.envelope(s.T, max(r["c_env"], 0.0)) + 1e-12)
            self.assertGreaterEqual(r["gamma_env"] + 1e-12, abs(r["c_env"]))

    def test_timing_error_leaks_dc(self):
        """交換時刻を δt_k ずらすと直流応答は 2Σ(−1)^k δt_k。独立な誤差なら 2 乗平均は 4Nσ²。"""
        rng = np.random.default_rng(7)
        n, sigma = 16, 2e-5
        total = 0.0
        for _ in range(4000):
            total += (2 * np.sum((-1.0) ** np.arange(n) * rng.normal(0, sigma, n))) ** 2
        self.assertAlmostEqual(total / 4000 / (4 * n * sigma**2), 1.0, delta=0.08)
        shift = rng.normal(0, sigma, n)
        s = m.make_sequence(n, 0.0, "cross", "cpmg", centers=m.cpmg_times(n) + shift)
        _, w = s.window()
        self.assertAlmostEqual(w[0], (2 * np.sum((-1.0) ** np.arange(n) * shift)) ** 2, delta=1e-6 * w[0])
        # モデルの期待値（低周波では窓関数に 4Nσ² が足される）
        ideal = m.make_sequence(n, 0.0, "cross", "cpmg")
        noisy = m.make_sequence(n, 0.0, "cross", "cpmg", jitter=sigma)
        self.assertAlmostEqual(noisy.window()[1][0] - ideal.window()[1][0], 4 * n * sigma**2, delta=1e-12)

    def test_asymmetry_leaks_dc(self):
        """枝の間隔の非対称 eps は直流応答 eps·T/2 を残す。"""
        s = m.make_sequence(8, 1e-3, "cross", "udd", eps=1e-6)
        self.assertAlmostEqual(s.window()[1][0], (1e-6 / 2 * s.T) ** 2, delta=1e-18)
        vib = m.Vibration(slope=4.0)
        none = m.vib_variance(m.make_sequence(0), vib)
        clean = m.vib_variance(m.make_sequence(64, 1e-3, "cross", "udd"), vib)
        leak = m.vib_variance(m.make_sequence(64, 1e-3, "cross", "udd", eps=1e-6), vib) - clean
        self.assertAlmostEqual(leak / none, (1e-6 / 2) ** 2, delta=0.02 * (1e-6 / 2) ** 2)

    def test_conductor_formula(self):
        cond = m.Config("c", density=19250.0, metal=True)
        self.assertAlmostEqual(cond.c7 / (m.C_LIGHT * cond.radius**6), 143 / (16 * pi), places=12)
        self.assertLess(cond.kappa(), 0.15 * BASE.kappa())
        self.assertAlmostEqual(cond.a, BASE.a)          # DP の率は球の半径に依らない（R ≪ σ）


if __name__ == "__main__":
    unittest.main(verbosity=2)
