"""One predeclared 5 s YY test, with separate environmental phase records.

This module deliberately has no DP parameters and never fits the YY signal.
The CSV contains per-window, matched-filter phase estimates, in radians.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2

T = 5.0
RATE_CAP = 0.030
ALPHA_CAL = ALPHA_TEST = 0.025
N_SIGNAL = 2200
N_CAL = {"gaussian": 1000, "bounded": 10000}


def envelope(t, bound):
    """Sharp upper limit on YY with c <= bound and gamma >= abs(c)."""
    if not (0 <= t < math.inf and 0 <= bound < math.inf):
        raise ValueError("Nonnegative finite duration and bound required")
    return -0.5 * math.expm1(-4 * t * bound)


def cutoff(n, yy_limit, alpha):
    """Smallest k for which Pr(K >= k | null) <= alpha; n+1 means never."""
    p = (1 + yy_limit) / 2
    k = int(binom.isf(alpha, n, p)) + 1
    if not binom.sf(k - 1, n, p) <= alpha < binom.sf(k - 2, n, p):
        raise ArithmeticError("Binomial tail check failed")
    return k


def upper_from_statistic(method, value, reserve):
    """One-sided environmental limit. Reserve is external, never estimated here."""
    if not (0 <= value < math.inf and 0 <= reserve < math.inf):
        raise ValueError("Statistic and safety allowance must be finite and nonnegative")
    n = N_CAL[method]
    gate = envelope(T, RATE_CAP)
    if method == "gaussian":
        # Var(phi_A + phi_B) = 4t(gamma+c) >= 8tc, in rad^2.
        # Reserve in s^-1 covers the rise of c over the sensor-derived bound.
        q = float(chi2.ppf(ALPHA_CAL, n - 1) / (n - 1))
        b = value / q / (8 * T) + reserve
        limit = envelope(T, b)
        fields = dict(sum_variance_rad2=value, upper_c_per_s=b,
                      max_sample_variance_rad2=8 * T * (RATE_CAP - reserve) * q,
                      reserve_per_s=reserve)
    else:
        # sin(phi_A) sin(phi_B) <= (1-cos(phi_A + phi_B))/2, pointwise.
        if value > 1:
            raise ValueError("Mean of bounded score must lie in [0,1]")
        radius = math.sqrt(math.log(1 / ALPHA_CAL) / (2 * n))
        limit = min(1.0, value + radius + reserve)
        fields = dict(mean_Q=value, max_mean_Q=gate - reserve - radius,
                      reserve_YY=reserve, one_sided_radius=radius)
    return dict(method=method, n_cal=n, **fields, upper_environment_YY=limit,
                target_YY=gate, calibration_pass=bool(limit <= gate))


def read_calibration(path, method):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, []) != ["phi_A_rad", "phi_B_rad"]:
            raise ValueError("CSV header must be phi_A_rad,phi_B_rad")
        rows = list(reader)
    if len(rows) != N_CAL[method] or any(len(r) != 2 for r in rows):
        raise ValueError(f"Expected {N_CAL[method]} rows, two columns, no omissions")
    phases = np.asarray(rows, dtype=float)
    if not np.isfinite(phases).all():
        raise ValueError("Nonfinite phase")
    sums = phases.sum(axis=1)
    return (float(sums.var(ddof=1)) if method == "gaussian"
            else float(np.mean(np.sin(sums / 2) ** 2)))


def decide(calibration, matches=None):
    result = dict(calibration)
    if not result["calibration_pass"]:
        result["decision"] = "inconclusive_calibration"
        return result
    k = cutoff(N_SIGNAL, result["target_YY"], ALPHA_TEST)
    result.update(n_signal=N_SIGNAL, critical_matches=k, decision="await_signal")
    if matches is not None:
        if not isinstance(matches, int) or not 0 <= matches <= N_SIGNAL:
            raise ValueError(f"Expected an integer between 0 and {N_SIGNAL}")
        result.update(matches=matches,
                      decision="exceeds_calibrated_null" if matches >= k else "inconclusive_signal")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gaussian-reserve-rate", type=float, help="s^-1, unwrapped zero-mean Gaussian model")
    group.add_argument("--bounded-reserve-yy", type=float, help="unitless, phase-only model")
    parser.add_argument("--matches", type=int, help="number of YY matches out of exactly 2200 trials")
    args = parser.parse_args()
    if args.gaussian_reserve_rate is not None:
        mode, allowance = "gaussian", args.gaussian_reserve_rate
    else:
        mode, allowance = "bounded", args.bounded_reserve_yy
    obs = read_calibration(args.csv, mode)
    print(json.dumps(decide(upper_from_statistic(mode, obs, allowance), args.matches),
                     indent=2, allow_nan=False))
