"""Recompute DP predictions and compare them with a signal-independent envelope."""
import argparse
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
from math import (asinh, atanh, erf, exp, hypot, log, log1p, pi, sin, sinh, sqrt)
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.constants import G, hbar
from scipy.optimize import brentq
from scipy.stats import binom, chi2

from calibrate import (ALPHA_TEST, N_CAL, N_SIGNAL, RATE_CAP, T, cutoff, envelope,
                       upper_from_statistic)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
M, L, SIGMA, D = 1e-14, 10.0, 10.0, 10.0  # kg and micrometres
GAMMA, C0 = 0.030, 0.015  # environmental values used only for the reference forecast


def f(r_um):
    if r_um == 0:
        return 1e6 / (sqrt(pi) * SIGMA)
    return 1e6 * erf(r_um / (2 * SIGMA)) / r_um


A = G * M**2 / hbar * (f(0) - f(L))


def u(d):
    return G * M**2 / hbar * (f(d) - f(hypot(d, L)))


def ref_c(d):
    return GAMMA * 2 ** (-d / 10)


def yx(t, g, c):
    if t < 0 or g + 1e-14 < abs(c):
        raise ValueError("Unphysical dephasing matrix or time")
    plus, minus = exp(-2*t*(g+c)), exp(-2*t*(g-c))
    return (minus - plus)/2, (minus + plus)/2


def dp(t, d=D, gamma=GAMMA, c=None):
    if c is None:
        c = ref_c(d)
    if abs(c) > gamma + 1e-14:
        raise ValueError("Invalid environmental rates")
    return yx(t, gamma + A, c + u(d))


def critical(t, yy):
    """The smallest upper rate compatible with one positive mean; no significance claim."""
    return -log1p(-2 * yy) / (4*t) if 0 <= yy < .5 and t > 0 else None


def death(d, c, any_zz):
    g, v, w = GAMMA + A, c + u(d), u(d)
    if not any_zz and hypot(v, w) <= g:
        return None
    def cond(t):
        return sinh((g-v)*t)*sinh((g+v)*t) - (1 if any_zz else sin(w*t)**2)
    safe = brentq(lambda t: sinh((g-v)*t)*sinh((g+v)*t)-1, 0, 100)
    if any_zz:
        return safe
    if w*safe >= pi:
        raise ArithmeticError("Check additional entanglement revivals")
    return brentq(cond, 1e-6, safe + 1e-8)


def fixed_design(n, null, alternative, alpha=ALPHA_TEST):
    k = cutoff(n, null, alpha)
    return dict(n=n, cutoff=k, false_positive=float(binom.sf(k-1,n,(1+null)/2)),
                power=float(binom.sf(k-1,n,(1+alternative)/2)))


def exact_plan(null, alt, alpha=.05, max_n=50000):
    if null >= alt:
        return {"status": "overlap"}
    p0, p1 = (1+null)/2, (1+alt)/2
    start = 1
    while start <= max_n:
        n = np.arange(start, min(2*start+127,max_n+1))
        k = binom.isf(alpha,n,p0).astype(int)+1
        found = np.flatnonzero((binom.sf(k-1,n,p0) <= alpha) & (binom.sf(k-1,n,p1) >= .9))
        if found.size:
            return dict(status="ok", **fixed_design(int(n[found[0]]),null,alt,alpha))
        start = int(n[-1])+1
    return {"status": f"over_{max_n}"}


def check_inputs(path):
    # Read data only. Never import or run any code from the archive.
    worst = 0.
    counts = {}
    with ZipFile(path) as z:
        for name in ("time", "distance", "noise"):
            with TextIOWrapper(z.open(f"results/{name}.csv"),encoding="utf-8-sig") as stream:
                rows = 0
                for r in csv.DictReader(stream):
                    rows += 1
                    d,g,c = (float(r[k]) for k in ("d_um","gamma_per_s","c_per_s"))
                    t = float(r.get("t_s", T))
                    pred = dp(t,d,g,c) + yx(t,g,c)
                    names = ("DP_YY","DP_XX","matched_YY","matched_XX") if name == "time" else (
                        "DP_YY_5s","DP_XX_5s","control_YY_5s","control_XX_5s")
                    archive = np.array([float(r[k]) for k in names])
                    err = np.max(np.abs(archive-pred))
                    if not np.isfinite(err) or err > 1e-12:
                        raise ArithmeticError(f"{name}.csv record {rows}: error {err}")
                    worst = max(worst, float(err))
                counts[name] = rows
    if counts != dict(time=21014,distance=351,noise=246):
        raise ValueError(counts)
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), rows=counts,
                compared_values=4*sum(counts.values()), max_abs_YY_XX_error=worst)


def save_csv(name, records):
    rows = list(records)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",encoding="utf-8",newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def compare(t,d):
    c = ref_c(d)
    pred,xx = dp(t,d)
    limit = envelope(t,RATE_CAP)
    return dict(t_s=t, d_um=d, c_reference_per_s=c, yy_reference_env=yx(t,GAMMA,c)[0],
                yy_DP=pred, xx_DP=xx, yy_env_max=limit, gap=pred-limit,
                critical_c_per_s=critical(t,pred),
                yy_DP_min=dp(t,d,GAMMA,-GAMMA)[0], yy_DP_max=dp(t,d,GAMMA,GAMMA)[0])


def calibration_plan(power):
    # Expected calibration distribution is a design assumption, not a measurement.
    var = 4*T*(GAMMA+C0)
    n = N_CAL["gaussian"]
    data = []
    for reserve in (0.,.001,.0025,.003,.004,.005,.0075,.01):
        case = upper_from_statistic("gaussian",var,reserve)
        lim = case["max_sample_variance_rad2"]
        prob = float(chi2.cdf((n-1)*lim/var, n-1))
        data.append(dict(reserve_per_s=reserve, max_sample_variance_rad2=lim,
                         pass_probability=prob, unconditional_power=prob*power))
    save_csv("calibration.csv",data)
    n2 = N_CAL["bounded"]
    eq = (1-exp(-var/2))/2
    alt = upper_from_statistic("bounded", eq, .01)
    pmin = 1-exp(-2*n2*max(0,alt["max_mean_Q"]-eq)**2)
    return {"assumed_true_sum_variance_rad2":var, "gaussian_n":n,
            "gaussian_plan":data[2], "bounded_n":n2,
            "bounded_plan":dict(reserve_YY=.01, max_mean_Q=alt["max_mean_Q"],
                                reference_expected_Q=eq, pass_probability_lower=pmin,
                                unconditional_power_lower=pmin*power)}


def run(archive=None):
    OUT.mkdir(exist_ok=True)
    y,x = dp(T)
    cap = envelope(T,RATE_CAP)
    def cross(c):
        return brentq(lambda t:dp(t,c=c)[0]-envelope(t,RATE_CAP),.0001,25)
    plan = fixed_design(N_SIGNAL,cap,y)
    result = dict(evidence="simulation_only_no_external_calibration",
                  reference=compare(T,D), a_per_s=A, u_per_s=u(D), total_gamma=A+GAMMA,
                  total_v=u(D)+C0, rate_from_ratio=atanh(y/x)/(2*T),
                  death_s=death(D,C0,False), safe_s_all_c=death(D,GAMMA,True),
                  cross_s=cross(C0), cross_s_worst_c=cross(-GAMMA),
                  c_for_DP_equality=asinh(cap*exp(2*(GAMMA+A)*T))/(2*T)-u(D),
                  cross_um=brentq(lambda d:dp(T,d)[0]-cap,5,40),
                  exact_known_cap=exact_plan(cap,y), signal_after_calibration=plan,
                  **calibration_plan(plan["power"]))
    if archive is not None:
        result["verification"] = check_inputs(archive)
    save_csv("time.csv", (compare(i/100,D) for i in range(1501)))
    save_csv("distance.csv", (dict(**compare(T,i/10),death_s_noCP=death(i/10,ref_c(i/10),False),
                          safe_s_any_ZZ=death(i/10,ref_c(i/10),True)) for i in range(50,401)))
    save_csv("rate.csv", (dict(B_per_s=b,env_max=envelope(T,b),gap=y-envelope(T,b),
                           **exact_plan(envelope(T,b),y)) for b in
                           (.0,.01,.015,.02,.0225,.025,.03,.035,.04,.045,.05)))
    save_csv("sign.csv", (dict(c_per_s=i/10000,yy_DP=dp(T,c=i/10000)[0],
                               gap=dp(T,c=i/10000)[0]-cap) for i in range(-300,301)))
    txt = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    (OUT/"summary.json").write_text(txt+"\n",encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",type=Path,help="path to the original yy_simulation.zip")
    run(parser.parse_args().verify)
