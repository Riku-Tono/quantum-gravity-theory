"""Match three independent Gaussian fields to DP. Distances in um, rates in s^-1."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.constants import G, hbar
from scipy.optimize import least_squares, minimize
from scipy.special import erf, roots_legendre, roots_jacobi, spherical_jn
from scipy.stats import binom


OUT = Path(__file__).resolve().parent / "results"
MASS, SIGMA, T, L = 1e-14, 10., 5., 5.5
R = 1e6 * (3*MASS/(4*np.pi*3500))**(1/3)
K = 1e6*G*MASS**2/hbar
EXCHANGE = 64*.001/T
ALPHA, POWER = .05, .90
SHORT = np.arange(18., 30.01, .5)
LONG = np.r_[SHORT, np.arange(31., 51.), np.arange(52., 91., 2.), np.arange(95., 301., 5.)]
TEST = np.arange(1805, 30000, 10) / 100.


def response(ds, order=320, nt=20):
    """Map a radial spectral measure to [a, u(D_1), ...]."""
    q, w = roots_legendre(order)
    k, dk = (q+1)*8/SIGMA, w*8/SIGMA
    phi, v = roots_legendre(nt)
    ell = L*np.r_[1., np.cos((phi+1)*np.pi/2)]
    weight = np.r_[1-EXCHANGE, v*EXCHANGE/2]
    form = 3*spherical_jn(1, k*R)/(k*R)
    mat = np.empty((len(ds)+1, order))
    mat[0] = 1-np.sinc(k[:, None]*ell/np.pi) @ weight
    for i in range(0, len(ds), 96):
        d = ds[i:i+96, None]
        kd = k*d/np.pi
        shifted = (d[..., None]-ell)*k[:, None]/np.pi
        reverse = (d[..., None]+ell)*k[:, None]/np.pi
        mat[i+1:i+1+len(d)] = np.sinc(kd) - (np.sinc(shifted)+np.sinc(reverse)) @ weight/2
    mat *= dk*form**2
    dp = mat @ (2*K/np.pi*np.exp(-(SIGMA*k)**2))

    def mixture(params):
        # Log widths and log *unnormalized* positive field amplitudes.
        s, c = np.exp(params).reshape(2, 3)
        x2 = (k[:, None]*s)**2
        spectrum = 4/np.sqrt(np.pi)*c*s*x2*np.exp(-x2)
        pieces = mat @ spectrum
        jac = np.column_stack((mat @ (spectrum*(3-2*x2)), pieces))
        return np.sum(pieces, axis=1), jac
    return dp, mixture


def seed():
    # x = (sigma/s)^2. The spatial difference vanishes linearly as x -> 0.
    # Approximate the resulting sqrt(x) weight with Gauss-Jacobi quadrature.
    z, w = roots_jacobi(3, 0., .5)
    x = (1+z[::-1])/2
    return np.log(np.r_[SIGMA/np.sqrt(x), K*w[::-1]/(SIGMA*np.sqrt(np.pi)*2**2.5*x)])


def fit(ds):
    target, model = response(ds)
    p = seed()
    limits = np.log([[6.]*3+[.00001]*3, [160.]*3+[20.]*3])
    for power in (1, 2, 4):
        scale = max(abs(model(p)[0]-target))

        def residual(x):
            return ((model(x)[0]-target)/scale)**power

        def jacobian(x):
            values, jac = model(x)
            return (power/scale)*(((values-target)/scale)**(power-1))[:, None]*jac

        result = least_squares(residual, p, jac=jacobian, bounds=limits, x_scale='jac',
                               ftol=1e-12, xtol=1e-13, gtol=1e-12, max_nfev=5000)
        if not result.success:
            raise ArithmeticError(result.message)
        p = result.x
    if len(ds)>len(SHORT):
        p = polish(p, target, model)
    order = np.argsort(p[:3])
    p = np.r_[p[:3][order], p[3:][order]]
    return p, float(np.max(abs(model(p)[0]-target)))


def real_space(ds, p):
    """Independent integration over separation and angle of random points in two balls."""
    q, w = roots_legendre(20)
    x = 1+q
    h = R*x
    weights = 3*x*x*(1-3*x/4+x**3/16)*w
    widths, strengths = np.exp(p).reshape(2, 3)

    def f(r):
        r = np.asarray(r)[..., None, None]
        pair = np.sqrt((r-h[:, None]*q)**2+h[:, None]**2*(1-q*q))
        dp = K*erf(pair/(2*SIGMA))/pair
        alt = sum(c*np.exp(-(pair/(2*s))**2) for s,c in zip(widths, strengths))
        return (np.stack([dp, alt]) @ (w/2)) @ weights

    t, v = roots_legendre(36)
    ell = L*np.r_[1., np.cos((t+1)*np.pi/2)]
    weight = np.r_[1-EXCHANGE, v*EXCHANGE/2]
    d = np.r_[0., ds]
    return f(d) - ((f(d[:,None]-ell) + f(d[:,None]+ell))/2) @ weight


def channels(rates):
    a, u = rates[0], rates[1:]
    if not np.all(np.abs(u)<a):
        raise ArithmeticError("invalid phase covariance")
    return np.exp(-2*T*np.stack([a-u, a+u]))


def parity(ch):
    return np.stack([(ch[0]+ch[1])/2, (ch[0]-ch[1])/2])


def log_remainder(x):
    # (1+x)*log(1+x)-x, retaining accuracy at nearly identical probabilities.
    p = x*x*(1/2+x*(-1/6+x*(1/12+x*(-1/20+x/30))))
    return np.where(abs(x)<.001, p, (1+x)*np.log1p(x)-x)


def kl(means1, means0):
    # Binary relative entropy for +/-1 variables, in nats.
    return sum((1+s*means0)*log_remainder(s*(means1-means0)/(1+s*means0))/2 for s in (-1, 1))


def polish(p, target, model):
    """Local minimax refinement of the broad fit, using forward KL on the training set."""
    h1 = channels(target)
    scale = np.max(kl(h1, channels(model(p)[0])).mean(axis=0))
    step = .05

    def constraints(z):
        values, jac = model(p + step*z[:6])
        h0 = channels(values)
        loss = kl(h1, h0).mean(axis=0)
        slope = (h0-h1)/(1-h0**2)*(-2*T*h0)
        deriv = (slope[0,:,None]*(jac[0]-jac[1:]) + slope[1,:,None]*(jac[0]+jac[1:]))/2
        return z[-1]-loss/scale, np.column_stack((-step*deriv/scale, np.ones(len(loss))))
    problem = dict(type='ineq', fun=lambda z: constraints(z)[0], jac=lambda z: constraints(z)[1])
    opt = minimize(lambda z: z[-1], np.r_[np.zeros(6), 1.], jac=lambda z: np.r_[np.zeros(6), 1.],
                   constraints=problem, method="SLSQP", bounds=[(-5.,5.)]*6+[(0.,1.1)],
                   options=dict(ftol=1e-10, maxiter=500))
    if not opt.success or np.min(constraints(opt.x)[0]) < -1e-7:
        raise ArithmeticError(opt.message)
    return p+step*opt.x[:6]


def one_distance(ds, y1, y0):
    """Illustrative simple vs simple test. Distance chosen from known theoretical means."""
    i = np.argmax(abs(y1-y0))
    sign = int(np.sign(y1[i]-y0[i]))
    p0, p1 = (1+sign*y0[i])/2, (1+sign*y1[i])/2
    shots = 6_000_000
    critical = int(binom.isf(ALPHA, shots, p0))+1
    alpha = binom.sf(critical-1, shots, p0)
    power = binom.sf(critical-1, shots, p1)
    if not alpha <= ALPHA < binom.sf(critical-2, shots, p0):
        raise ArithmeticError("nonconservative cutoff")
    return dict(D_um=float(ds[i]), shots=shots, multiply_YY_by=sign,
                p_plus_gauss=p0, p_plus_DP=p1, min_positive=critical,
                alpha=alpha, power=power, miss_probability=binom.cdf(critical-1, shots, p1))


def compare(ds, truth, candidate):
    ch1, ch0 = channels(truth), channels(candidate)
    x1, y1 = parity(ch1)
    x0, y0 = parity(ch0)
    # The more informative experiment reveals which of the two coherences
    # was sampled. Randomizing the sign or erasing it reproduces either axis.
    forward = kl(ch1, ch0).mean(axis=0)
    reverse = kl(ch0, ch1).mean(axis=0)
    measured = np.maximum(kl(x1, x0), kl(y1, y0))
    if np.any(measured > forward*(1+1e-8)+1e-20):
        raise ArithmeticError("data processing failed")
    k10 = float(kl(2*POWER-1, 2*ALPHA-1))
    k01 = float(kl(2*ALPHA-1, 2*POWER-1))
    gap = abs(truth[1:]-candidate[1:])
    return dict(n_grid=len(ds), delta_a_s_inv=float(candidate[0]-truth[0]),
                max_abs_du_s_inv=float(max(gap)), D_at_max_du_um=float(ds[gap.argmax()]),
                max_abs_dYY=float(max(abs(y1-y0))), max_abs_dXX=float(max(abs(x1-x0))),
                D_at_max_forward_um=float(ds[forward.argmax()]),
                max_forward_nats=float(max(forward)), max_reverse_nats=float(max(reverse)),
                necessary_shots=max(k10/max(forward), k01/max(reverse)),
                single_YY_test=one_distance(ds, y1, y0),
                ideal_parity_necessary_shots=max(k10/max(measured),
                    k01/max(kl(parity(ch0), parity(ch1)).ravel())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="save the fit and test curves")
    mode.add_argument("--check", action="store_true", help="replay saved coefficients and check the tables")
    args = parser.parse_args()
    if args.check:
        saved = json.loads((OUT/"refit.json").read_text(encoding="utf-8"))
    if np.intersect1d(LONG, TEST).size:
        raise ValueError("test grid overlaps fit distances")
    truth, model = response(TEST)
    reference, check = response(TEST, 448, 32)
    x, y = parity(channels(truth))
    curves = dict(D_um=TEST, dp_u_s_inv=truth[1:], dp_XX=x, dp_YY=y)
    results = {}
    for label, points in (("short", SHORT), ("wide", LONG)):
        if args.check:
            fit0 = saved['fits'][label]
            p = np.log(np.r_[fit0["widths_um"], fit0["strengths_s_inv"]])
            target, train = response(points)
            error = float(np.max(abs(train(p)[0]-target)))
        else:
            p, error = fit(points)
        alt, _ = model(p)
        delta = max(np.max(abs(truth-reference)), np.max(abs(alt-check(p)[0])))
        ids = np.array([0, 15, 46, 85, 110, 430, 602, 1072, 1900, len(TEST)-1])
        real = real_space(TEST[ids], p)
        discrepancy = np.max(abs(real-np.stack([truth,alt])[:, np.r_[0,ids+1]]))
        if max(delta, discrepancy)>1e-11:
            raise ArithmeticError("failed quadrature check")
        x, y = parity(channels(alt))
        curves.update({label+"_u_s_inv": alt[1:], label+"_XX": x, label+"_YY": y})
        cases = {}
        for key, select in (("near", TEST<30), ("full", TEST<300)):
            mask = np.r_[True, select]
            cases[key] = compare(TEST[select], truth[mask], alt[mask])
        results[label] = dict(train_n=len(points), widths_um=np.exp(p[:3]).tolist(),
                              strengths_s_inv=np.exp(p[3:]).tolist(), train_max_rate_error_s_inv=error,
                              quadrature_change_s_inv=float(delta), real_space_change_s_inv=float(discrepancy),
                              tests=cases)
    data = dict(sigma_um=SIGMA, R_um=R, L_um=L, T_s=T, exchange_fraction=EXCHANGE,
                dp_a_s_inv=float(truth[0]), alpha=ALPHA, power=POWER, fits=results)
    rendered = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    if args.check:
        def verify(x, y):
            if isinstance(x, dict):
                if x.keys()!=y.keys():
                    raise ValueError("different keys")
                for key in x:
                    verify(x[key], y[key])
            elif isinstance(x, int):
                if x!=y:
                    raise ValueError((x, y))
            else:
                np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-12)
        verify(data, saved)
        grid = np.genfromtxt(OUT/"refit.csv", names=True, delimiter=",")
        if tuple(curves)!=grid.dtype.names:
            raise ValueError("unexpected columns")
        for name, row in curves.items():
            np.testing.assert_allclose(row, grid[name], rtol=0., atol=1e-11)
        print("Saved parameters, tables, two quadrature orders and real-space checks agree.")
    else:
        print(rendered)
    if args.write:
        OUT.mkdir(exist_ok=True)
        (OUT/"refit.json").write_text(rendered+"\n", encoding="utf-8")
        with (OUT/"refit.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(curves)
            writer.writerows(zip(*curves.values(), strict=True))


if __name__ == "__main__":
    main()
