"""校正精度 0.00018 s⁻¹ の装置条件の表を作り直す。results/ の同名ファイルを上書きする。

実行: py -3.14 -B calibration_spec/run.py
すべて仮定した雑音モデルでのシミュレーションで、実機データは含まない。
"""
import csv
import json
from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

import spec as s
from spec import A, B, BASE, DC_REF, POINTS, PLAN, ROOT, T, est, ph

OUT = s.HERE / "results"
SEED = 20261229
REPS = 400000
NAMES = dict(vib="振動の加速度 ASD", jitter="交換時刻ずれ", white="相対位置の白色雑音", floor="白色フロアの率")
LOG9 = {0.0: 96.84, 1e-4: 96.34, 1.8e-4: 95.10, 1.9e-4: 94.91, 5e-4: 81.67, 1e-3: 36.13}
LOG11 = [(0, 0, 4.06), (0, 1, 7.56), (-1, 1, 20.33)]
QUIET = replace(BASE, jitter=3e-9, white=0.03)     # 時刻ずれと位置雑音を下げた装置
QTAG = "時刻ずれ 3 ns・位置雑音 0.03 pm/√Hz"
CAP = 0.3                 # 推奨値の上限。これより広い許容幅は「実質制約なし」として切る


def save(name, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows


def num(x):
    return None if x is None else float(x)


# ------------------------------------------------------------------ 0. 前回の表の再現
def reproduce(pp, cut):
    nodes = {str(L): ph.node(L) for L in (5.5, 7.75, 10.0)}
    log9 = []
    for i, (dc, ref) in enumerate(LOG9.items()):
        r = est.simulate(5.5, 450000, 5000, reps=1_000_000, seed=SEED + i, residual_c=dc)
        log9.append(dict(dc_per_s=dc, within_pct=100 * r["p_abs_010"], log9_pct=ref, sd_um=r["sd_valid"]))
    # log11 の校正ずれ表は Codex の乱数系列をそのまま使う（主案 = 計画 12）
    table = pp.make_map()
    na, ma, nb, mb = pp.PLANS[12]
    combos = [(0, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1), (1, -1)]
    log11 = []
    for j, (da, db) in enumerate(combos):
        a = pp.observe(pp.true_channels(pp.A, dc=da * DC_REF), na, ma, 80000, pp.rng(40, 12, j))
        _, f = pp.train(a, table)
        row = dict(dc_A=da * DC_REF, dc_B=db * DC_REF)
        for k, null in enumerate((True, False)):
            b = pp.observe(pp.true_channels(pp.B, stationary=null, dc=db * DC_REF), nb, mb, 80000, pp.rng(41, 12, j, k))
            row["false_positive_pct" if null else "move_power_pct"] = 100 * float((pp.contrast(f, b["z"]) > cut).mean())
        log11.append(row)
    save("reproduce_log9.csv", log9)
    save("reproduce_log11.csv", log11)
    return dict(nodes_um=nodes, log9=log9, log11=log11)


# ------------------------------------------------------------------ 1. 雑音源ごとの内訳
def budget(hw=BASE, tag="基準"):
    rows = []
    for key, (L, ds) in POINTS.items():
        c = s.channels(ds, L, hw)
        P, M = s.pm(ds, L, hw)
        a, u = ph.rates(np.asarray(ds), L)
        for i, d in enumerate(ds):
            signed = {k: s.SIGN[k] * float(c[k][i]) for k in s.CHANNELS}
            rows.append(dict(hardware=tag, config=key, L_um=L, D_um=d, **signed, c_env=sum(signed.values()),
                             abs_sum=sum(abs(v) for v in signed.values()), floor_g=float(c["floor_g"][i]),
                             P=float(P[i]), M=float(M[i]), dp_a=float(a[i]), dp_u=float(u[i]),
                             mean_phase_rad=float(c["bias"][i]),
                             cal_stat_per_s=float(s.cal_stat(key, PLAN[key][1], hw)[i])))
    return rows


# ------------------------------------------------------------------ 2. 許容される偏り
def limits(hw=BASE, tag="基準"):
    rows = []
    for i, key in enumerate("AB"):
        out = s.campaign(key, reps=1_000_000, seed=SEED + 20 + i, hw=hw)
        sd, k = float(np.nanstd(out)), s.response(key)
        bl, rl = s.bias_limit(sd), s.random_limit(sd)
        stat = s.cal_stat(key, PLAN[key][1], hw)
        rows.append(dict(hardware=tag, config=key, main_shots=PLAN[key][0], cal_per_point=PLAN[key][1],
                         baseline_within_pct=100 * s.within(out), sd_um=sd, k_left=k["du"][0], k_right=k["du"][1],
                         bias_limit_um=bl, dc_limit_fixed=bl / k["du"].sum(),
                         random_limit_um=rl, dc_limit_random=rl / k["du"].sum(),
                         cal_stat_sigma_um=float(np.hypot(*(k["du"] * stat))),
                         separability_left=float(s.separability(key, hw)[0]),
                         separability_right=float(s.separability(key, hw)[1])))
    return rows


# ------------------------------------------------------------------ 3. 1 項目ずつの許容幅
def tolerances(lim, hw=BASE, tag="基準"):
    rows = []
    for row in lim:
        key, limit = row["config"], row["bias_limit_um"]
        L, ds = POINTS[key]
        w = s.channel_weight(key, hw)
        for name, ch in (("vib", "vib"), ("jitter", "cp_jitter"), ("white", "cp_position"), ("floor", "floor")):
            up, dn = s.tolerance(key, name, limit, hw)
            f = lambda x: abs(s.bias(key, hw.scaled(**{name: x}), replace(hw.scaled(**{name: x}), **{name: 0.0})))
            g = lambda x: float(np.nan_to_num(f(x), nan=np.inf)) - limit
            erase = 1.0 if g(1.0) <= 0 else brentq(g, 1e-3, 1.0)
            rows.append(dict(hardware=tag, config=key, item=NAMES[name], kind="相対", plus=num(up), minus=num(dn),
                             sigma_bias_per_unit_rate_error_um=w[ch],
                             level_for_no_calibration=erase, base_value=getattr(hw, name)))
        up, dn = s.tolerance(key, "dD", limit, hw)
        rows.append(dict(hardware=tag, config=key, item="校正時の D のずれ", kind="μm", plus=num(up), minus=num(dn)))
        phase = s.tolerance(key, "phase", limit, hw)
        c = s.channels(ds, L, hw)
        rel = phase / float(c["bias"][0])
        rows.append(dict(hardware=tag, config=key, item="平均位相の補正残り", kind="rad", plus=num(phase), minus=num(phase),
                         asymmetry_stability_rel=rel, asymmetry_stability_fm=rel * hw.eps * L * 1e9,
                         shots_to_track_third_of_limit=float(s.phase_tracking_shots(key, phase / 3, hw)[0])))
        # 補助センサーの自己雑音。和と差に同じだけ乗る分は打ち消し、差だけが残る
        k = s.response(key)
        rows.append(dict(hardware=tag, config=key, item="センサー雑音の和と差の不均衡", kind="rad²",
                         plus=limit / abs(k["eM"].sum()), minus=limit / abs(k["eP"].sum())))
    return rows


def level_map(lim, hw=BASE):
    """装置の雑音レベルを下げたときに、必要な把握精度がどれだけ緩むか（図 1 用）。"""
    rows = []
    for row in lim:
        key, limit = row["config"], row["bias_limit_um"]
        for name in ("vib", "jitter", "white", "floor"):
            for x in np.geomspace(0.1, 2.0, 27):
                up, dn = s.tolerance(key, name, limit, hw.scaled(**{name: x}))
                vals = [abs(v) for v in (up, dn) if v is not None]
                rows.append(dict(config=key, item=name, level=x, tolerance=min(vals) if vals else None))
    return rows


# ------------------------------------------------------------------ 4. 校正の統計と干渉計だけの場合
def statistics():
    rows = []
    for key, (L, ds) in POINTS.items():
        k = s.response(key)["du"]
        for m in (1000, 5000, 20000, 80000):
            st = s.cal_stat(key, m)
            rows.append(dict(config=key, method="補助センサーの位相（区間数 m）", n=m, sd_left=st[0], sd_right=st[1],
                             common_equiv=float(np.hypot(*(k * st)) / k.sum()), days=2 * m * T / 86400))
        for name, d in (("遠方ペア D=100 μm（干渉計の 2 値出力）", 100.0), ("遠方ペア D=300 μm", 300.0)):
            unit = float(s.interferometer_stat(L, d, 1.0))
            for target in (DC_REF, DC_REF / 2):
                n = (unit / target) ** 2
                rows.append(dict(config=key, method=name, n=n, sd_left=target, sd_right=target, common_equiv=target,
                                 days=n * T / 86400, newton_u=float(s.newton_u(d, L)),
                                 sigma_dependence=float(ph.rates(d, L, 10.5)[1] - ph.rates(d, L, 9.5)[1])))
    return rows


def shots_trade():
    """本測定を増やすと、許される校正ずれがどこまで広がるか（A 配置）。"""
    rows = []
    k = s.response("A")["du"].sum()
    for i, (n, m) in enumerate([(400000, 5000), (450000, 5000), (600000, 5000), (800000, 20000),
                                (1000000, 20000), (2000000, 40000), (4000000, 80000)]):
        out = s.campaign("A", total=n, cal=m, reps=REPS, seed=SEED + 40 + i)
        sd = float(np.nanstd(out))
        rows.append(dict(main_shots=n, cal_per_point=m, sd_um=sd, baseline_within_pct=100 * s.within(out),
                         dc_limit_fixed=s.bias_limit(sd) / k, dc_limit_random=s.random_limit(sd) / k,
                         days=(n + 2 * m) * T / 86400))
    rows.append(dict(main_shots="無限", cal_per_point="無限", sd_um=0.0, baseline_within_pct=100.0,
                     dc_limit_fixed=s.TOL / k, dc_limit_random=s.random_limit(0.0) / k))
    return rows


# ------------------------------------------------------------------ 5. 条件の組と模擬実験での確認
def balanced(key, lim, hw=BASE, phase_share=0.2):
    """6 項目に偏りを均等に割り振った組。位相は 2 次で効くので決定論的な偏りとして先に引く。"""
    row = next(r for r in lim if r["config"] == key)
    L, ds = POINTS[key]
    k, w = s.response(key), s.channel_weight(key, hw)
    fixed = phase_share * row["bias_limit_um"]
    phase = float(np.sqrt(2 * fixed / abs(k["eM"].sum())))
    rest = brentq(lambda x: s.normal_within(fixed, np.hypot(row["sd_um"], x)) - s.TARGET, 0.0, 0.1)
    share = rest / np.sqrt(5)
    h = 1e-4
    up, dn = s.pm(np.asarray(ds) + h, L, hw), s.pm(np.asarray(ds) - h, L, hw)
    slope = k["eP"] * (up[0] - dn[0]) / (2 * h) + k["eM"] * (up[1] - dn[1]) / (2 * h)
    raw = dict(vib=share / abs(2 * w["vib"]), jitter=share / abs(2 * w["cp_jitter"]),
               white=share / abs(2 * w["cp_position"]), floor=share / abs(w["floor"]),
               dD=share / float(np.hypot(*slope)), phase=phase)
    down = lambda v: float(f"{v:.1g}") if float(f"{v:.1g}") <= v else float(f"{v * 0.85:.1g}")
    return raw, {name: down(min(v, CAP)) for name, v in raw.items()}


def confirm(lim_by_hw):
    rows = []
    cases = [("A", BASE, "基準"), ("B", BASE, "基準"), ("B", QUIET, QTAG), ("A", QUIET, QTAG)]
    for i, (key, hw, tag) in enumerate(cases):
        raw, spec = balanced(key, lim_by_hw[tag], hw)
        rng = np.random.default_rng(SEED + 60 + i)
        for label, sd in (("ずれなし", {}), ("均等割り（丸める前）", raw), ("均等割り（1 桁に丸めた推奨値）", spec),
                          ("推奨値の 2 倍", {n: 2 * v for n, v in spec.items()})):
            eP, eM, phase = s.draw_errors(key, sd, REPS, rng, hw)
            out = s.campaign(key, eP=eP, eM=eM, phase=phase, reps=REPS, seed=rng, hw=hw)
            rows.append(dict(config=key, hardware=tag, case=label, within_pct=100 * s.within(out),
                             mean_bias_um=float(np.nanmean(out) - 10), sd_um=float(np.nanstd(out)),
                             invalid_pct=100 * float(np.isnan(out).mean()), **sd))
    return rows


# ------------------------------------------------------------------ 6. 反転点の移動検定（log11）への効き方
def movement(pp, cut, specs, hw=BASE, tag="基準", fp_ref=None):
    """Codex の移動検定（本測定 200 万 + 400 万回）に、校正のずれがどう効くか。

    specs は (A の推奨値, B の推奨値)。fp_ref を渡すと、Codex の境界の代わりに
    「ずれなしで同じ誤検出率になる境界」をこの装置の対照から決める。
    """
    table = pp.make_map()
    na, ma, nb, mb = pp.PLANS[12]
    offset = ph.node(B) - ph.node(A)
    seeds = iter(np.random.SeedSequence([SEED, 80, int(hw.jitter * 1e12)]).spawn(64))

    def c0(dA=(0, 0), dB=(0, 0), null=True, relA=None, relB=None):
        ePA, eMA = relA if relA is not None else s.du_to_errors(np.array(dA, float))
        ePB, eMB = relB if relB is not None else s.du_to_errors(np.array(dB, float))
        f = pp.forecast(np.asarray(s.sigma_hat(A, POINTS["A"][1], ePA, eMA)))
        return float(pp.contrast(f, s.z_corrected(B, POINTS["B"][1], ePB, eMB, shift=offset if null else 0.0)))

    def sample(null, rng, eA=(0.0, 0.0, 0.0), eB=(0.0, 0.0, 0.0), reps=200000):
        za = s.scores("A", na, ma, *eA, reps=reps, seed=rng, hw=hw)
        f = table(est.invert_scores(za, A, POINTS["A"][1]))
        zb = s.scores("B", nb, mb, *eB, reps=reps, seed=rng, hw=hw, shift=offset if null else 0.0)
        return np.where(np.isfinite(f[:, 0]), pp.contrast(f, zb), -np.inf)

    null, alt = (sample(flag, np.random.default_rng(next(seeds))) for flag in (True, False))
    if fp_ref is not None:
        cut = float(np.quantile(null, 1 - fp_ref))
    stats = {name: (float(np.mean(x[np.isfinite(x)])), float(np.std(x[np.isfinite(x)]))) for name, x in (("null", null), ("alt", alt))}
    fp0, pw0 = float((null > cut).mean()), float((alt > cut).mean())
    predict = lambda shift, name: float(norm.sf((cut - stats[name][0] - shift) / stats[name][1]))
    h = 1e-6
    coef = {}
    for name, kw in (("A_left", dict(dA=(h, 0))), ("A_right", dict(dA=(0, h))),
                     ("B_left", dict(dB=(h, 0))), ("B_right", dict(dB=(0, h)))):
        coef[name] = (c0(**kw) - c0(**{k: tuple(-np.array(v)) for k, v in kw.items()})) / (2 * h) / stats["null"][1]
    # log11 の表を線形応答で当て直す
    check = []
    for da, db in [(0, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1), (1, -1)]:
        shift = c0((da * DC_REF,) * 2, (db * DC_REF,) * 2) - c0()
        check.append(dict(hardware=tag, dc_A=da * DC_REF, dc_B=db * DC_REF, predicted_fp_pct=100 * predict(shift, "null"),
                          predicted_power_pct=100 * predict(c0((da * DC_REF,) * 2, (db * DC_REF,) * 2, null=False)
                                                            - c0(null=False), "alt")))
    # 雑音源ごと：校正が率を相対 ρ だけ多く見積もったときのずれ（A と B で同じ ρ／片方だけ）
    rows = []
    room = norm.isf(fp0) - norm.isf(0.05)           # 誤検出率 5% までの余裕（標準偏差の単位）
    for ch in s.CHANNELS:
        def errors(key, rho):
            L, ds = POINTS[key]
            c = s.channels(ds, L, hw)
            if ch == "floor":
                return 2 * T * rho * (c["floor_g"] + c["floor"]), 2 * T * rho * (c["floor_g"] - c["floor"])
            if ch == "vib":
                return 4 * T * rho * c["vib"], 0 * c["vib"]
            return 0 * c[ch], 4 * T * rho * c[ch]
        for where in ("A と B 同じ", "A だけ", "B だけ"):
            def shift(rho):
                ra = errors("A", rho) if where != "B だけ" else None
                rb = errors("B", rho) if where != "A だけ" else None
                return (c0(relA=ra, relB=rb) - c0()) / stats["null"][1]
            slope = (shift(1e-4) - shift(-1e-4)) / 2e-4
            rows.append(dict(hardware=tag, channel=ch, where=where, z_shift_per_unit_rate_error=slope,
                             rate_error_for_fp_5pct=abs(room / slope) if slope else None,
                             random_rate_sd_for_fp_5pct=float(np.sqrt((norm.isf(fp0) / norm.isf(0.05)) ** 2 - 1) / abs(slope)),
                             fp_pct_at_10pct=100 * predict(shift(0.1) * stats["null"][1], "null"),
                             fp_pct_at_minus_10pct=100 * predict(shift(-0.1) * stats["null"][1], "null")))
    # 装置誤差を入れた模擬実験。別々に校正（誤差は独立）と、交互に測って同じ校正を共有（相対誤差が共通）
    mc = [dict(hardware=tag, case="ずれなし", scale=0.0, false_positive_pct=100 * fp0, move_power_pct=100 * pw0)]
    sdA, sdB = specs
    common = {n: min(sdA[n], sdB[n]) for n in ("vib", "jitter", "white", "floor")}
    reps = 200000
    for scale in (1.0, 0.5, 0.25):
        for label in ("A と B を別々に校正（誤差は独立）", "A と B を交互に測り校正を共有（相対誤差が共通）"):
            out = {}
            for is_null in (True, False):
                rng = np.random.default_rng(next(seeds))
                shared = None
                a_sd, b_sd = ({n: scale * v for n, v in d.items()} for d in (sdA, sdB))
                if label.startswith("A と B を交互"):
                    shared = {n: rng.standard_normal((reps, 1)) for n in common}
                    a_sd.update({n: scale * v for n, v in common.items()})
                    b_sd.update({n: scale * v for n, v in common.items()})
                eA = s.draw_errors("A", a_sd, reps, rng, hw, shared)
                eB = s.draw_errors("B", b_sd, reps, rng, hw, shared)
                x = sample(is_null, rng, eA, eB, reps)
                out["false_positive_pct" if is_null else "move_power_pct"] = 100 * float((x > cut).mean())
            mc.append(dict(hardware=tag, case=label, scale=scale, **out))
    return dict(hardware=tag, cut=cut, baseline_fp_pct=100 * fp0, baseline_power_pct=100 * pw0, null_sd=stats["null"][1],
                z_shift_per_du=coef, common_A=coef["A_left"] + coef["A_right"], common_B=coef["B_left"] + coef["B_right"],
                du_for_fp_5pct=dict(A_common=abs(room / (coef["A_left"] + coef["A_right"])),
                                    B_common=abs(room / (coef["B_left"] + coef["B_right"]))),
                spec_A=sdA, spec_B=sdB, shared_spec=common, log11_check=check, channels=rows, mc=mc)


# ------------------------------------------------------------------ 7. 振動を測る・消す
def vibration():
    px = s.load("px_model", ROOT / "path_exchange" / "model.py")
    vib = px.Vibration(slope=4.0)
    cache = {}

    def c10(n, eps=BASE.eps, jit=BASE.jitter, v=vib):
        key = (n, eps, jit, v)
        if key not in cache:
            seq = px.make_sequence(n, 1e-3, "cross", "udd", eps=eps, jitter=jit)
            cache[key] = float(px.vib_variance(seq, v) / (2 * seq.T))
            seq.release()
        return cache[key]

    coupling = lambda L: px.MASS * L * 1e-6 / px.hbar
    rows = []
    for L in (A, B):
        scl = (L / 10) ** 2
        g = s.FLOOR_G * scl
        ref = scl * c10(64)
        a_of = lambda n: float(ph.rates(100.0, L, fraction=n * ph.TAU / T)[0])
        for n in (32, 40, 48, 56, 64, 72, 80, 96):
            c = scl * c10(n)
            row = dict(L_um=L, n_exchange=n, c_vib=c, c_vib_ideal=scl * c10(n, 0.0, 0.0),
                       c_vib_quiet=scl * c10(n, 3e-8, 3e-9),
                       white_equiv_asd=2 * np.sqrt(c) / coupling(L),
                       slope_sensitivity=float(np.log(scl * c10(n, v=px.Vibration(slope=4.1)) / c) / 0.1))
            if n < 64:
                # 単粒子のコヒーレンス exp(−T(g+a+c_vib)) を n 回と 64 回で比べ、差から振動だけを読む
                c1, c2 = np.exp(-T * (g + a_of(n) + c)), np.exp(-T * (g + a_of(64) + ref))
                unit = np.sqrt((1 - c1**2) / c1**2 + (1 - c2**2) / c2**2) / (T * (c - ref))
                row.update(coherence=float(c1), shots_each_for_10pct=float((unit / 0.10) ** 2),
                           shots_each_for_5pct=float((unit / 0.05) ** 2),
                           ratio_to_64=c / ref, dp_a_change=a_of(n) - a_of(64))
            rows.append(row)
    return rows, dict(coupling_A=coupling(A), coupling_B=coupling(B),
                      asd_for_dc_ref_A=2 * np.sqrt(DC_REF) / coupling(A), asd_for_dc_ref_B=2 * np.sqrt(DC_REF) / coupling(B))


def cadence(tol):
    """校正と本測定を何回はさめば、ゆっくりした変動が許容幅の 1/3 に収まるか。"""
    rows = []
    for key, days in (("A", 26.6), ("B", 74.1)):
        for name in ("vib", "jitter", "white", "floor"):
            t = next(r for r in tol if r["config"] == key and r["hardware"] == "基準" and r["item"] == NAMES[name])
            allow = min(abs(t["plus"]), abs(t["minus"])) / 3
            for rate in (0.01, 0.03, 0.10):
                k = int(np.ceil(s.drift_sd(rate, days, 1) / allow))
                rows.append(dict(config=key, item=NAMES[name], random_walk_per_rtday=rate, allowed_sd=allow,
                                 cycles=k, cycle_hours=24 * days / k))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    pp = s.load("pp_model", ROOT / "path_prediction" / "model.py")
    with (ROOT / "path_prediction" / "results" / "thresholds.csv").open(encoding="utf-8") as f:
        cut = float(list(csv.DictReader(f))[12]["critical"])
    summary = dict(evidence="simulation_only_assumed_noise_model", dc_ref_per_s=DC_REF,
                   base_hardware=asdict(BASE), quiet_hardware=asdict(QUIET))
    summary["reproduce"] = reproduce(pp, cut)
    print("再現", [(r["dc_per_s"], round(r["within_pct"], 2), r["log9_pct"]) for r in summary["reproduce"]["log9"]])
    print("log11", [(r["dc_A"], r["dc_B"], round(r["false_positive_pct"], 2)) for r in summary["reproduce"]["log11"]])
    save("budget.csv", budget() + budget(QUIET, QTAG))
    lim = {"基準": limits(), QTAG: limits(QUIET, QTAG)}
    save("limits.csv", [r for rows in lim.values() for r in rows])
    tol = tolerances(lim["基準"]) + tolerances(lim[QTAG], QUIET,
                                                QTAG)
    save("tolerances.csv", tol)
    save("level_map.csv", level_map(lim["基準"]))
    save("statistics.csv", statistics())
    save("shots_trade.csv", shots_trade())
    conf = save("confirm.csv", confirm(lim))
    specs = {key: balanced(key, lim["基準"])[1] for key in "AB"}
    specs.update({key + "_quiet": balanced(key, lim[QTAG], QUIET)[1] for key in "AB"})
    summary["recommended_sd"] = specs
    summary["limits"] = [r for rows in lim.values() for r in rows]
    summary["confirm"] = conf
    base = movement(pp, cut, (specs["A"], specs["B"]))
    quiet = movement(pp, cut, (specs["A_quiet"], specs["B_quiet"]), QUIET, QTAG, fp_ref=base["baseline_fp_pct"] / 100)
    save("movement_check.csv", base["log11_check"])
    save("movement_channels.csv", base["channels"] + quiet["channels"])
    save("movement_mc.csv", base["mc"] + quiet["mc"])
    summary["movement_test"] = [base, quiet]
    vib_rows, vib_info = vibration()
    save("vibration.csv", vib_rows)
    summary["vibration"] = vib_info
    save("cadence.csv", cadence(tol))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False,
                                                 default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())
                                      + "\n", encoding="utf-8")
    print("完了")


if __name__ == "__main__":
    main()
