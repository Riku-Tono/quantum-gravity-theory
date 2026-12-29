"""回帰テスト。実行: py -3.14 -B calibration_spec/test_spec.py"""
import numpy as np

import spec as s
from spec import BASE, POINTS, ROOT, T, est, ph


def test_channels_rebuild_codex_environment():
    for L, ds in POINTS.values():
        env = ph.environment(np.asarray(ds), L)
        P, M = s.pm(ds, L)
        c = s.channels(ds, L)
        b = sum(s.SIGN[k] * c[k] for k in s.CHANNELS)
        assert np.allclose(P, env["P"], rtol=1e-12) and np.allclose(M, env["M"], rtol=1e-12)
        assert np.allclose(b, env["b"], rtol=1e-10, atol=1e-15)


def test_vibration_coefficients_match_path_exchange():
    assert abs(s.vib10() - ph.VIB10) < 1e-15
    px = s.load("px_model_test", ROOT / "path_exchange" / "model.py")
    for eps, jit in ((0.0, 0.0), (3e-7, 0.0), (1e-7, 3e-8)):
        seq = px.make_sequence(64, 1e-3, "cross", "udd", eps=eps, jitter=jit)
        direct = px.vib_variance(seq, px.Vibration(slope=4.0)) / (2 * seq.T)
        seq.release()
        assert abs(s.vib10(s.Hardware(jitter=jit, eps=eps)) / direct - 1) < 1e-9


def test_response_matches_codex_systematic():
    for shift in (-0.001, 0.0005, 0.001):
        mine = s.sigma_hat(5.5, (18.5, 21.0), *s.du_to_errors(np.full(2, shift)))
        assert abs(mine - est.systematic(shift=shift)) < 1e-12
    assert abs(10 + s.bias("A", phase=0.1) - est.systematic(phase=0.1)) < 1e-12
    k = s.response("A")["du"]
    assert abs(k.sum() - 115.46) < 0.05 and k[0] > k[1] > 0


def test_nodes_and_far_tail():
    assert abs(ph.node(5.5) - 19.577728) < 1e-6 and abs(ph.node(7.75) - 19.779943) < 1e-6
    for L in (5.5, 7.75):
        assert abs(s.newton_u(100.0, L) - ph.rates(100.0, L)[1]) < 1e-9
        # 遠方では σ を 9.5 から 10.5 に変えても交差率が変わらない
        assert abs(ph.rates(100.0, L, 9.5)[1] - ph.rates(100.0, L, 10.5)[1]) < 1e-9


def test_campaign_reproduces_baseline_and_log9():
    out = s.campaign("A", reps=300000, seed=11)
    assert abs(s.within(out) - 0.9684) < 0.003 and abs(np.nanstd(out) - 0.0464) < 0.0005
    eP, eM = s.du_to_errors(np.full(2, 1.8e-4))
    shifted = s.campaign("A", eP=eP, eM=eM, reps=300000, seed=12)
    assert abs(s.within(shifted) - 0.9510) < 0.003
    sd = float(np.nanstd(out))
    assert 1.7e-4 < s.bias_limit(sd) / s.response("A")["du"].sum() < 2.0e-4


def test_casimir_dominates_b_left():
    wa, wb = s.channel_weight("A"), s.channel_weight("B")
    assert wb["cp_jitter"] > 5 * wa["cp_jitter"] > 0
    # 振動とフロアは L² で増え、応答は 1/L² で減るので、重みは A と B でほぼ同じ
    assert abs(wb["vib"] / wa["vib"] - 1) < 0.06 and abs(wb["floor"] / wa["floor"] - 1) < 0.06
    ja = min(abs(x) for x in s.tolerance("A", "jitter", 0.0216))
    jb = min(abs(x) for x in s.tolerance("B", "jitter", 0.0229))
    assert 0.09 < ja < 0.12 and 0.015 < jb < 0.03


def test_calibration_statistics():
    assert np.allclose(s.cal_stat("A", 5000), [1.24e-4, 1.02e-4], rtol=0.01)
    # 干渉計の 2 値出力だけで 1.8e-4 まで決めるには 400 万回級が要る
    n = (float(s.interferometer_stat(5.5, 100.0, 1.0)) / 1.8e-4) ** 2
    assert 3.5e6 < n < 4.6e6
    assert abs(s.drift_sd(0.05, 27.0, 3) - 0.05) < 1e-12


def test_draw_errors_zero_and_scale():
    rng = np.random.default_rng(1)
    eP, eM, phase = s.draw_errors("A", {}, 10, rng)
    assert not eP.any() and not eM.any() and not phase.any()
    eP, eM, _ = s.draw_errors("B", dict(jitter=0.02), 200000, rng)
    c = s.channels(POINTS["B"][1], 7.75)
    assert not eP.any() and abs(eM[:, 0].std() / (4 * T * c["cp_jitter"][0] * 0.04) - 1) < 0.02


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} 件すべて通過")
