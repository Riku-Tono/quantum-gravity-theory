"""回帰テスト。実行: py -3.14 -B white_floor/test_floor.py"""
import numpy as np

import floor as f
import sources as src
from floor import Floor, POINTS, T, UM, cs, ph


def test_legacy_floor_rebuilds_calibration_spec():
    for L, ds in POINTS.values():
        P, M = f.pm(ds, L)
        P0, M0 = cs.pm(ds, L)
        ch = cs.channels(ds, L)
        g, c = f.rates(ds, L)
        assert np.allclose(P, P0, rtol=1e-13) and np.allclose(M, M0, rtol=1e-13)
        assert np.allclose(g, ch["floor_g"], rtol=1e-13) and np.allclose(c, ch["floor"], rtol=1e-13)


def test_campaign_matches_calibration_spec():
    assert np.allclose(f.campaign("A", reps=20000, seed=7), cs.campaign("A", reps=20000, seed=7), equal_nan=True)


def test_local_noise_does_not_bias_sigma():
    for key in "AB":
        for fl in (Floor(gas=0.02), Floor(local=0.02), Floor(gas=0.043, local=0.01)):
            assert abs(f.bias(key, fl, Floor())) < 1e-6


def test_common_force_bias_matches_response():
    for key, total in (("A", 115.46), ("B", 60.43)):
        L, _ = POINTS[key]
        c = 1e-5
        slope = f.bias(key, Floor(common=c / f.damp(L)), Floor()) / c
        assert abs(slope / cs.response(key)["du"].sum() - 1) < 2e-3 and abs(slope - total) < 0.2
    # 相関が逆符号（電荷の符号が逆、双極子が逆向き）なら偏りも逆になる
    assert f.bias("A", Floor(common=1e-3, coherence=-1.0), Floor()) < 0 < f.bias("A", Floor(common=1e-3), Floor())


def test_gas_numbers():
    assert abs(src.RADIUS / UM - ph.R) < 1e-12
    assert abs(src.mean_speed(4.0) - 145.46) < 0.01
    p = src.gas_pressure(0.020, 4.0)
    assert abs(p / 3.1192e-15 - 1) < 1e-4 and abs(src.gas_rate(p, 4.0) - 0.020) < 1e-15
    assert abs(src.gas_rate(1e-15, 4.0, shadow=True) / src.gas_rate(1e-15, 4.0) - 2) < 1e-12
    assert src.gas_saturation_length(4.0) < 1e-9 < 0.1 * UM


def test_blackbody_closed_forms():
    small = 0.05 * UM
    for t in (4.0, 8.0):
        assert abs(src.bb_scatter_exact(small, t) / (src.bb_scatter(t) * small**2) - 1) < 1e-3
        assert abs(src.bb_absorb_exact(small, t, 1e-4) / (src.bb_absorb(t, 1e-4) * small**2) - 1) < 1e-3
    assert abs(src.bb_scatter(8.0) / src.bb_scatter(4.0) - 2**9) < 1e-9
    assert abs(src.bb_absorb(8.0, 1e-4) / src.bb_absorb(4.0, 1e-4) - 2**6) < 1e-9
    assert abs(src.temp_for(0.020, 10 * UM, "scatter") - 9.418) < 1e-3
    assert abs(src.im_beta(1e-5) - 2.884e-6) < 1e-9


def test_scatter_coherence_limits():
    assert abs(src.bb_coherence(1e-9, 6.0) - 1) < 1e-9
    vals = [src.bb_coherence(d * UM, 6.0) for d in (5, 10, 20, 40)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert src.bb_coherence(20 * UM, 4.0) > src.bb_coherence(20 * UM, 8.0)
    g, c = f.rates(np.array([18.5, 21.0]), 5.5, Floor(temp=8.0))
    assert np.all(c < g) and c[0] > c[1] > 0


def test_force_noise_matches_path_exchange():
    px = cs.load("px_model_floor", f.ROOT / "path_exchange" / "model.py")
    cfg = px.Config()
    assert abs(src.accel_asd(0.005, cfg.L) / px.white_equivalent_asd(0.005, cfg) - 1) < 1e-12
    assert abs(src.accel_rate(cfg.L, src.accel_asd(0.02, cfg.L)) - 0.02) < 1e-15
    assert abs(src.charge_rate(10 * UM, src.E_CHARGE, src.field_asd(0.02, 10 * UM)) - 0.02) < 1e-15


def test_statistics_formulas():
    P, M = (float(v[0]) for v in cs.pm(np.array([100.0]), 5.5))
    a, u = (float(v) for v in ph.rates(100.0, 5.5))
    assert abs(f.pair_sd(P + 2 * T * (a + u), M + 2 * T * (a - u), 1.0) / cs.interferometer_stat(5.5, 100.0, 1.0) - 1) < 1e-12
    v = np.exp(-0.02 * T)
    assert abs(f.single_sd(0.02, 1000) - np.sqrt((1 - v * v) / 1000) / (v * T)) < 1e-15


def test_far_pair_sees_only_common():
    vib = (5.5 / 10) ** 2 * cs.vib10()
    p, m, c, u = f.far_pair(5.5, Floor(gas=0.02, local=0.02))
    assert abs(c - vib) < 1e-15 and abs((p - m) / (4 * T) - (c + u)) < 1e-15 and abs(u) < 5e-6
    assert abs(f.far_pair(5.5, Floor(common=0.0026))[2] - vib - 0.0026 * f.damp(5.5)) < 1e-15
    # 仮置きの c は D で半減するので、1 mm 先では見えない
    assert f.far_pair(5.5, f.LEGACY)[2] - vib < 1e-20


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} 件すべて通過")
