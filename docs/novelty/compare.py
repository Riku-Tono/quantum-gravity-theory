"""Geometry, calibration and alternative-model checks accompanying the novelty review. Distances in um, rates in s^-1."""
import csv
import json
import sys
from math import erf, exp, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.constants import G, hbar
from scipy.optimize import brentq, least_squares
from scipy.special import roots_legendre

ROOT = Path(__file__).resolve().parents[2]
SIGMA, MASS, T = 10.0, 1e-14, 5.0
R = 1e6 * (3 * MASS / (4 * pi * 3500)) ** (1/3)
K = 1e6 * G * MASS**2 / hbar
FRAC = 64 * 0.001 / T
A, B = 5.5, 7.75
D = {A: np.array([18.5, 21.0]), B: np.array([18.75, 21.0])}


def average_kernel(width, n=24, single=False, terms=None):
    """Independently average a Gaussian kernel, or a positive scale mixture for DP.

    t = 1/s is the inverse Gaussian length. The DP integral has flat dt
    on [0,1/width]. The distance h between two random points in a ball
    has h/R in [0,2]. Integrate over their relative orientation analytically.
    """
    q, w = roots_legendre(n)
    x = 1 + q
    h = R*x
    weights = w*3*x*x*(1-3*x/4+x**3/16)
    if single:
        t, wt = np.array([1/width]), np.ones(1)
    else:
        z, v = roots_legendre(terms or n)
        t, wt = (z+1)/(2*width), v/(2*width*sqrt(pi))
    b = t[:, None]**2/4

    def kernel(r):
        r = np.asarray(r)[..., None, None]
        u = 2*r*b*h
        s = np.divide(np.sinh(u), u, out=np.ones_like(u), where=u != 0)
        return (np.exp(-b*(r*r+h*h))*s*weights*wt[:, None]).sum(axis=(-2, -1))
    return kernel


def point(r):
    return erf(r/(2*SIGMA))/r


def prior_root(L):
    # Wang et al. (A34) or Trillo & Navascues Eq. (20), with D = d + L. Solve for the
    # vanishing finite difference, NOT the vanishing entanglement eigenvalue.
    return brentq(lambda d: point(d+2*L) + point(d) - 2*point(d+L), 17-L, 23-L) + L


def rates(f, d, L, n=24, fraction=FRAC):
    q, w = roots_legendre(n)
    ell = L*np.r_[1, np.cos(pi*(q+1)/2)]
    weight = np.r_[1-fraction, w*fraction/2]
    y = np.asarray(d)[..., None]
    a = f(0) - f(ell) @ weight
    u = f(d) - (f(y-ell) + f(y+ell)) @ weight / 2
    return a, u


def root(f, L, n=24, fraction=FRAC, dc=0.0):
    return brentq(lambda d: rates(f, d, L, n, fraction)[1]+dc, 17, 23)


def score(f, L, scale, n=24, dc=0.0):
    a, u = rates(f, D[L], L, n)
    return np.exp(-2*T*scale*a)*np.sinh(2*T*(scale*u+dc))


def ratio(z):
    return z[0]/(z[0]-z[1])


def pair(fn):
    a, b = fn(A), fn(B)
    return dict(A_um=a, B_um=b, shift_um=b-a)


def plane(h):
    # Normal dipoles, uncorrelated over an infinite plane. Potential, not field.
    return lambda r: (1+(np.asarray(r)/(2*h))**2)**(-1.5)


def compare(n):
    f = average_kernel(SIGMA, n)
    dp = pair(lambda L: root(f, L, n))
    za, zb = (score(f, L, K, n) for L in (A, B))
    dc = 0.00075
    noisy = pair(lambda L: root(f, L, n, dc=dc*(L/A)**2/K))
    r = ratio(score(f, A, K, n, dc))
    s_est = brentq(lambda s: ratio(score(average_kernel(s, n), A, K, n))-r, 9.6, 10.4)
    est = pair(lambda L: root(average_kernel(s_est, n), L, n))
    def gauss(s):
        return average_kernel(s, n, single=True)
    width = brentq(lambda s: rates(gauss(s), dp['A_um'], A, n)[1], 12, 16)
    alt = pair(lambda L: root(gauss(width), L, n))
    height = brentq(lambda h: rates(plane(h), dp['A_um'], A, n)[1], 17, 22)
    electric = pair(lambda L: root(plane(height), L, n))
    # Pick the plane amplitude by 2 T a(A) = 1, maximizing the leading
    # small-cross-rate term at A. This does not match the A scores exactly.
    strength = 1/(2*T*rates(plane(height), D[A], A, n)[0])
    matches = []
    for c0 in [1.2, 4.0]:
        def residual(p):
            return score(gauss(p[0]), A, p[1], n)-za
        result = least_squares(residual, [width, c0], bounds=([12, 0.1], [16, 10]),
                               ftol=1e-14, xtol=1e-14, gtol=1e-14)
        s, c = result.x
        if not result.success or np.max(abs(result.fun))>1e-10:
            raise ArithmeticError("Gaussian did not match the two A means")
        matches.append(dict(width_um=s, amplitude_s_inv=c, residual_A=result.fun.tolist(),
                            B=score(gauss(s), B, c, n).tolist(),
                            roots=pair(lambda L: root(gauss(s), L, n))))
    if abs(matches[0]['amplitude_s_inv']-matches[1]['amplitude_s_inv']) < 1:
        raise ArithmeticError('expected two distinct illustrative solutions')
    return dict(point_static=pair(prior_root), sphere_static=pair(lambda L: root(f, L, n, 0)),
                sphere_exchange=dp, Z_A=za.tolist(), Z_B=zb.tolist(),
                L2_background=dict(A_rate_s_inv=dc, roots=noisy, fitted_sigma_um=s_est,
                                   predicted_from_A=est, B_minus_prediction_um=noisy['B_um']-est['B_um']),
                gaussian_matching_A_root=dict(width_um=width, roots=alt,
                                              B_minus_DP_um=alt['B_um']-dp['B_um']),
                plane_matching_A_root=dict(height_um=height, amplitude_s_inv=strength,
                                           roots=electric, B_minus_DP_um=electric['B_um']-dp['B_um']),
                gaussian_matching_A_scores=matches)


def check_geometry(high, low):
    folder = ROOT/'studies'/'sigma_zero'/'results'
    with (folder/'geometry.csv').open(encoding='utf-8-sig') as file:
        geom = {float(row['L_um']): row for row in csv.DictReader(file)}
    with (folder/'settings.csv').open(encoding='utf-8-sig') as file:
        settings = {(float(r["L_um"]), float(r["D_um"])): r for r in csv.DictReader(file)}
    diff = []
    for key, col in [('point_static','point_static'), ('sphere_static','sphere_static'),
                     ('sphere_exchange','sphere_udd')]:
        for L, label in [(A, 'A_um'), (B, 'B_um')]:
            diff.append(abs(high[key][label]-float(geom[L][col])))
    for L, label in [(A, 'Z_A'), (B, 'Z_B')]:
        ref = [float(settings[L, d]['corrected']) for d in D[L]]
        np.testing.assert_allclose(high[label], ref, atol=1e-11, rtol=0)
    def values(part):
        if isinstance(part, dict):
            for item in part.values():
                yield from values(item)
        elif isinstance(part, list):
            for item in part:
                yield from values(item)
        else:
            yield part
    delta = max(abs(a-b) for a, b in zip(values(high), values(low), strict=True))
    if max(diff)>1e-9 or delta>1e-8:
        raise ArithmeticError((diff, delta))
    # Shared D diagnostic. Use ensemble means only, not logs of noisy counts.
    def v(L, dc):
        r = settings[L, 21.]
        p, m, y, x = [float(r[k]) for k in ('P', 'M', 'YY', 'XX')]
        return (np.log((x+y)/(x-y))-(p-m))/(4*T)+dc*(L/A)**2
    def contrast(dc):
        return (A/B)**2*v(B, dc)-v(A, dc)
    np.testing.assert_allclose(contrast(.00075), contrast(0), atol=1e-15, rtol=0)
    return dict(max_node_error_um=max(diff), max_numeric_change_16_to_32=delta,
                shared_D_contrast_s_inv=contrast(0))


def simulate(table, n):
    # Keep the v1.0.1 no-shift cutoff, estimator, acquisition and Q diagnostic.
    sys.path.insert(0, str(ROOT/'studies'/'path_prediction'))
    import validate as v
    v.check_lock()
    na, ma, nb, mb = v.PRIMARY
    with (v.OUT/'thresholds.csv').open(encoding='utf-8-sig') as file:
        cuts = [float(r['critical']) for r in csv.DictReader(file)
                if tuple(int(r[col]) for col in ('NA','mA','NB','mB')) == v.PRIMARY]
    cut, = cuts
    spline, cov = v.make_map(), v.predictive_cov(v.PRIMARY)
    reps, seed = 100_000, 2026123001
    models = [('DP', average_kernel(SIGMA,n), K, 0.),
              ('DP_plus_L2', average_kernel(SIGMA,n), K, .00075)]
    for i, fit in enumerate(table['gaussian_matching_A_scores']):
        models.append((f'Gaussian_{i+1}', average_kernel(fit['width_um'], n, single=True),
                       fit['amplitude_s_inv'], 0.))
    el = table['plane_matching_A_root']
    models.append(('plane', plane(el['height_um']), el['amplitude_s_inv'], 0.))
    models.append(('three_Gaussians', average_kernel(SIGMA, n, terms=3), K, 0.))
    rows = []
    for i, (name, kernel, scaling, dc) in enumerate(models):
        def channels(L):
            # P,M describe the same calibrated reference in every scenario.
            # The test kernel is invisible to it. A residual dc changes only
            # the cross rate of the existing environment, as in drift_study.
            p, m, *_ = v.true_channels(L)
            rate = dc*(L/A)**2
            if min((m-2*T*rate).min(), (p+2*T*rate).min()) < 0:
                raise ValueError('invalid environmental covariance')
            a, u = rates(kernel, D[L], L, n)
            if np.any(abs(u)>a):
                raise ValueError('invalid signal covariance')
            low = np.exp(-m-2*T*(scaling*(a-u)-rate))
            high = np.exp(-p-2*T*(scaling*(a+u)+rate))
            chan = (p, m, (low-high)/2, (low+high)/2)
            if name == 'DP':
                np.testing.assert_allclose(chan, v.true_channels(L), atol=1e-11, rtol=0)
            z = (np.exp(m)*low-np.exp(p)*high)/2
            np.testing.assert_allclose(z, score(kernel, L, scaling, n, rate), atol=1e-12, rtol=0)
            return chan, z
        a, za = channels(A)
        training = v.observe(a, na, ma, reps, np.random.default_rng([seed,i,0]))
        sigma, prediction = v.train(training, spline)
        b, zb = channels(B)
        holdout = v.observe(b, nb, mb, reps, np.random.default_rng([seed,i,1]))
        signs, move, comp, q = v.diagnostics(prediction, holdout, v.PRIMARY, cut, cov)
        rows.append(dict(model=name, Z_A=za.tolist(), Z_B=zb.tolist(),
                         finite_A=int(np.isfinite(sigma).sum()),
                         DP_fit_mean_um=float(np.nanmean(sigma)), both_signs=int(signs.sum()),
                         reject_no_shift=int(move.sum()), pass_Q=int(comp.sum()),
                         all_three=int((signs & move & comp).sum())))
    return dict(plan=v.PRIMARY, cut=cut, seed=seed, trials_per_model=reps, counts=rows)


def main():
    hi = compare(32)
    checks = check_geometry(hi, compare(16))
    output = dict(geometry=hi, checks=checks, diagnostic=simulate(hi, 32))
    path = Path(__file__).with_name("comparison.json")
    if sys.argv[1:] == ['--write']:
        path.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    elif sys.argv[1:]:
        raise SystemExit('usage: compare.py [--write]')
    else:
        saved = json.loads(path.read_text(encoding='utf-8'))
        def check(x, y):
            if isinstance(x, dict):
                if x.keys() != y.keys():
                    raise ValueError('unexpected keys')
                for k in x:
                    check(x[k], y[k])
            elif isinstance(x, (list, tuple)):
                for a, b in zip(x, y, strict=True):
                    check(a, b)
            elif isinstance(x, float):
                np.testing.assert_allclose(x, y, rtol=0, atol=1e-8)
            elif x != y:
                raise ValueError((x, y))
        check(output, saved)
        print("Replayed geometry and six simulation cases successfully.")
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
