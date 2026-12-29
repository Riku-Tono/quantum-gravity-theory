"""Conditional phase at the four published geometries. Lengths in um, rates in s^-1."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import G, c, hbar
from scipy.special import roots_legendre, spherical_jn
from scipy.stats import binom


MASS, SIGMA, T = 1e-14, 10., 5.
R = 1e6 * (3*MASS/(4*np.pi*3500))**(1/3)
K = 1e6 * G*MASS**2/hbar
C7 = 23*(1e6*c)*R**6*((5.7-1)/(5.7+2))**2/(4*np.pi)
FRAC = 64*.001/T
N, REPS, SEED = 100_000, 50_000, 2026123007
# L, D and nominal environmental g, b from ../sigma_zero/results/settings.csv
SITES = [(5.5, 18.5, .008759177358372271, -.00009257604758708621),
         (5.5, 21., .007065663280041262, .0014682867539080955),
         (7.75, 18.75, .03488622039530982, -.017706800390882876),
         (7.75, 21., .015163226249482607, .0017812489212308924)]


def geometry(L, D, n):
    """Radial Fourier quadrature for DP and the fixed three-Gaussian approximation."""
    if D <= L+2*R:
        raise ValueError("overlapping bodies")
    x, w = roots_legendre(n)
    ell = L*np.r_[1., np.cos(np.pi*(1+x)/2)]
    weights = np.r_[1-FRAC, w*FRAC/2]
    q, v = roots_legendre(2*n)
    q = 4.5*(q+1)
    v = 4.5*v*np.exp(-q*q)

    def terms(k, measure):
        form = 3*spherical_jn(1, k*R)/(k*R)
        def f(r):
            return np.sinc(np.outer(np.atleast_1d(r), k)/np.pi) @ (measure*form**2)
        a = (f(0)-f(ell)) @ weights
        u = (f(D)-(f(D-ell)+f(D+ell))/2) @ weights
        return np.array([a, u])

    dp = terms(q/SIGMA, 2*K*v/(np.pi*SIGMA))
    z, wt = roots_legendre(3)
    strength = K*wt/(2*np.sqrt(np.pi)*SIGMA)
    mix = sum(terms(q*(1+node)/(2*SIGMA), 4*amp*v*q*q/np.sqrt(np.pi))
              for node, amp in zip(z, strength, strict=True))

    def delta(p, d=D):
        return ((d-ell)**(-p)+(d+ell)**(-p))/2-d**(-p)

    newton = T*K*(delta(1) @ weights)
    cp = T*C7*(delta(7) @ weights)
    slope = -7*T*C7*(delta(8) @ weights)*1e-6  # rad/pm
    diff = T*C7*((delta(7, D+1e-4)-delta(7, D-1e-4)) @ weights)/200
    np.testing.assert_allclose(slope, diff, rtol=2e-9, atol=0)
    return np.r_[dp, mix, newton, cp, slope]


def moments(a, u, theta):
    """Cross-check the formulas by propagating the full |++> density matrix."""
    if a < abs(u):
        raise ValueError("invalid dephasing covariance")
    z = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    parity = z.prod(axis=1)
    diff = (z[:, None]-z[None, :])/2
    damping = T*np.sum((diff @ [[a, u], [u, a]])*diff, axis=2)
    rho = .25*np.exp(-damping-.5j*theta*(parity[:, None]-parity[None, :]))
    if np.linalg.eigvalsh(rho).min() < -1e-12:
        raise ArithmeticError("invalid output state")
    X, Y = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])
    I, Z = np.eye(2), np.diag([1., -1.])
    measured = [np.trace(rho @ np.kron(A, B)) for A, B in
                [(X, I), (I, X), (Y, Z), (Z, Y), (X, X), (Y, Y)]]
    r = np.exp(-T*a)
    x, y = r*np.cos(theta), r*np.sin(theta)
    xx, yy = r*r*np.cosh(2*T*u), r*r*np.sinh(2*T*u)
    np.testing.assert_allclose(measured, [x, x, y, y, xx, yy], rtol=0, atol=2e-14)
    return dict(XI=x, YZ=y, XX=xx, YY=yy)


def single_axis_test(target, alternatives, rng):
    """Two-sided, nonrandomized YZ test of mean zero at one preselected site."""
    lo = int(binom.ppf(.025, N, .5))
    def reject_prob(p):
        return binom.cdf(lo-1, N, p)+binom.sf(N-lo, N, p)
    p = (1+target)/2
    trials = rng.binomial(N, p, REPS)
    count = int(np.count_nonzero((trials < lo) | (trials > N-lo)))
    power = reject_prob(p)
    if reject_prob(.5) > .05 or abs(count/REPS-power) > 7*np.sqrt(power*(1-power)/REPS)+1/REPS:
        raise ArithmeticError("binomial calibration or simulation failed")
    # For simple pre-specified means compare the full count distributions.
    k = np.arange(N+1)
    ref = binom.pmf(k, N, p)
    tv = {name: .5*np.sum(abs(ref-binom.pmf(k, N, (1+value)/2)))
          for name, value in alternatives.items()}
    return dict(accept_inclusive=[lo, N-lo], size=reject_prob(.5), power=power,
                simulated_rejections=count, total_variation_vs_DP=tv)


def study(site, rng):
    L, D, g, b = site
    values = geometry(L, D, 48)
    np.testing.assert_allclose(values, geometry(L, D, 32), rtol=1e-11, atol=1e-12)
    a, u, a3, u3, theta_n, cp, slope = values
    theta_s = -T*u
    dp = dict(a=a+g, u=u+b)
    mix = dict(a=a3+g, u=u3+b)
    # Keep H and dephasing distinct. Only the last case ties H to the three kernels.
    cases = {name: moments(**rates, theta=phase) for name, rates, phase in [
        ("DP_smeared", dp, theta_s), ("three_passive", mix, 0.),
        ("three_same_H", mix, theta_s), ("DP_bare", dp, theta_n),
        ("three_bare", mix, theta_n), ("three_tied_H", mix, -T*u3)]}
    reference = cases["DP_smeared"]["YZ"]
    alternatives = {k: cases[k]["YZ"] for k in ("three_passive", "three_same_H", "three_tied_H")}
    result = single_axis_test(reference, alternatives, rng)
    return dict(L_um=L, D_um=D, dp_a=a, dp_u=u, three_a=a3, three_u=u3,
                smeared_rad=theta_s, bare_rad=theta_n, tied_rad=-T*u3,
                CP=dict(rad=cp, derivative_rad_per_pm=slope,
                        fractional_error_for_smeared_phase=abs(theta_s/cp),
                        distance_pm_for_smeared_phase=abs(theta_s/slope)),
                ideal_means=cases, ideal_YZ_test=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save results/phase.json")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    result = dict(sigma_um=SIGMA, R_um=R, T_s=T, exchange_fraction=FRAC,
                  shots_per_separate_test=N, repetitions=REPS, seed=SEED,
                  sites=[study(site, rng) for site in SITES])
    rendered = json.dumps(result, indent=2, allow_nan=False)
    print(rendered)
    if args.write:
        path = Path(__file__).resolve().parent / "results" / "phase.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(rendered+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
