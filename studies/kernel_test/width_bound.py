"""Fixed DP point against any nonnegative sum of at most three Gaussian kernels.

Run with --write to generate results/width_bound.json. The default verifies
the numerical inequalities and checks against the saved simulation. Only the
cone separation calculation uses a grid, with analytic interpolation estimates.
"""
import argparse
import json
from math import exp, log, sqrt

import numpy as np
from scipy.optimize import nnls
from scipy.stats import beta

from spatial import OUT, R, N as SWAPS, TAU, paths, radial, average, rates, environment

L, T = 5.5, 5.
D = np.array([18., 27., 48., 61., 99., 127.])
# XX at the farthest distance, followed by YY at every distance.
P = np.array([5, 6, 15, 8, 18, 16, 32])/100
RHO, ALPHA = .00110, .05
BUDGET = 32_000_000
REPS, SEED = 100_000, 2026123009
PER_OCTAVE = 512
EPS = .000060
D_FREE = np.array([18., 27., 48., 60., 100., 126., 166., 245.])
P_FREE = np.array([2, 3, 6, 4, 9, 10, 28, 5, 33])/100
RHO_FREE, BAND = .000780, .00075
FILE = OUT/'width_bound.json'


def raw(r, dc=0., dist=D):
    g, b = environment(dist, L, T)
    scale = np.exp(-2*T*(r[0]+g))
    z = 2*T*(r[1:]+b+dc)
    return np.r_[scale[-1]*np.cosh(z[-1]), scale*np.sinh(z)]


def inverse(m, dist=D):
    g, b = environment(dist, L, T)
    q = -np.log(m[0]**2-m[-1]**2)/2-2*T*g[-1]
    return np.r_[q, np.arcsinh(m[1:]*np.exp(q+2*T*g))]/(2*T)-np.r_[0., b]


def jacobian(r, dist=D):
    g, b = environment(dist, L, T)
    X = np.exp(-2*T*(r[0]+g))*np.cosh(2*T*(r[1:]+b))
    m = raw(r, dist=dist)
    mat = np.diag(np.r_[-m[0], X])
    mat[0, -1], mat[1:, 0] = m[-1], -m[1:]
    return 2*T*mat


def gradient_bound(m, rho, dist=D, p=P, extra=0.):
    """Uniform weighted dual norm bound on gradients of d @ inverse(mu).
    Valid throughout the weighted ball around m. See width_bound.md.
    """
    g, _ = environment(dist, L, T)
    x, y = m[0], m[1:]
    dx, *dy = rho/np.sqrt(p)+extra
    dy = np.array(dy)
    xm, xp, ym = x-dx, x+dx, abs(y[-1])+dy[-1]
    if not xm > ym:
        raise ArithmeticError('inverse not defined on whole ball')
    den = xm**2-ym**2
    factor = np.exp(2*T*(g-g[-1]))
    lo, hi = factor/xp, factor/sqrt(den)
    z = lo*y
    spread = hi*dy + (hi-lo)*abs(y)

    def bound(d):
        # q = 2 T a. C bounds |d(2T d.rate)/dq| with y held fixed.
        C = abs(d[0]+d[1:]@(z/np.hypot(1, z))) + abs(d[1:])@spread
        gy = abs(d[1:])*hi
        gy[-1] += C*ym/den
        gx = C*xm/den
        return np.linalg.norm(np.r_[gx, gy]/np.sqrt(p))/(2*T)
    return bound


def atom(s, n, dist=D):
    """Unnormalized Gaussian rates (a,u_1,...,u_6), one row per width."""
    d = np.r_[0., dist][:, None]
    ell = paths(L, n)
    h, w = radial(n)
    b = .25/s[:, None, None, None]**2

    def kernel(r):
        r = abs(r[..., None])
        z = 4*b*r*h
        form = np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0)
        return (np.exp(-b*(r-h)**2)*form) @ w
    return kernel(d)[:, :, 0]-average((kernel(d-ell)+kernel(d+ell))/2, T)


def grid(dist=D, octaves=14):
    s = np.exp2(np.arange(octaves*PER_OCTAVE+1)/PER_OCTAVE)
    W = np.vstack([atom(t, 12, dist) for t in np.array_split(s, 64)])
    W2 = np.vstack([atom(t, 16, dist) for t in np.array_split(s, 64)])
    A = W[:, 0]
    V = W/A[:, None]
    quadrature = np.max(abs(V-W2/W2[:, :1]))
    if quadrature > 1.e-6 or np.max(abs(V)) > 1.000001:
        raise ArithmeticError(('quadrature', quadrature))
    # Linear interpolation in log width. Use unscaled rates up to s=8
    # and the rates divided by <ell^2>/(4 s^2) at s >= 8.
    f = SWAPS*TAU/T
    m2 = L**2*(1-f/2)
    low = min(A[s <= 8])
    high = min((A*4*s**2/m2)[s >= 8])
    step = log(2)/PER_OCTAVE
    errors = {}
    for name, lower, curvature in [('low', low, 2.), ('high', high, 31.)]:
        err = curvature*step**2/8
        if not lower > err:
            raise ArithmeticError('nonpositive interpolated local rate')
        errors[name] = 2.000001*err/(lower-err)
    # The exact continuous ball averages suffice for both outer tails.
    c = (1-f)*(1-exp(-((L-2*R)**2-(2*R)**2)/4))
    errors['small_s'] = exp(-((dist[0]-L-2*R)**2-(2*R)**2)/4)/c
    z = 3*((dist[-1]+L+2*R)/(2*s[-1]))**2
    errors['large_s'] = z/(1-z)
    if max(errors.values()) + quadrature >= EPS:
        raise ArithmeticError(errors)
    # Include limiting vectors at zero and infinite width.
    report = dict(points=len(s), max_ratio_change_12_to_16=quadrature,
                  minimum_scaled_a=[low, high], error_terms=errors, allowance=EPS)
    return np.vstack([np.eye(1, len(dist)+1), V, np.ones((1, len(dist)+1))]), report


def segment(r):
    left, right = raw(r, -BAND, D_FREE), raw(r, BAND, D_FREE)
    mid = raw(r, dist=D_FREE)
    # Coordinatewise bound on distance to the chord (second derivative).
    err = (2*T*BAND)**2/2*np.maximum(abs(left), abs(right))
    box = np.maximum(abs(left-mid), abs(right-mid))+err
    return left, right, box, np.linalg.norm(err*np.sqrt(P_FREE))


def separate(V, r, common=False):
    """Prove separation numerically by a finite binary tree over all widths.

    Each leaf uses one hyperplane. The NNLS step only proposes the direction.
    Its validity is checked on every grid point of that leaf, including tails.
    """
    dist, p, rho = (D_FREE, P_FREE, RHO_FREE) if common else (D, P, RHO)
    scale = np.sqrt(p)
    B = jacobian(r, dist)
    A, y = (V@B.T)*scale, (B@r)*scale
    extra = 0.
    if common:
        # Remove the direction of adding one common rate to all u_i.
        e = scale*(B@np.r_[0., np.ones(len(dist))])
        e /= np.linalg.norm(e)
        A -= np.outer(A@e, e)
        y -= (y@e)*e
        extra = segment(r)[2]
    bound = gradient_bound(raw(r, dist=dist), rho, dist, p, extra)
    todo = [((0, len(V)-1),)*3]
    seen, margins = set(), []
    while todo:
        box = todo.pop()
        if box in seen:
            continue
        seen.add(box)
        # Find a candidate dual vector on a small subsample of each interval.
        ix = np.unique(np.concatenate([
            np.linspace(i, j, min(8, j-i)+1, dtype=int) for i, j in box]))
        x, _ = nnls(A[ix].T, y, maxiter=500)
        z = y-x@A[ix]
        norm = np.linalg.norm(z)
        if norm > 1.e-14:
            d = B.T@(scale*(z/norm))
            if common:
                d[-1] = -sum(d[1:-1])
            peak = max(np.max(V[i:j+1]@d) for i, j in box)
            d[0] -= peak + EPS*sum(abs(d[1:])) + 1.e-12
            # Check the corrected supports directly, without trusting NNLS.
            support = max(np.max(V[i:j+1]@d) for i, j in box)
            if support + EPS*sum(abs(d[1:])) >= 0.:
                raise ArithmeticError('insufficient support slack')
            if d@r > rho*bound(d):
                margins.append((d@r)/bound(d))
                continue
        k = int(np.argmax([j-i for i, j in box]))
        i, j = box[k]
        if j-i <= 1 or len(seen) > 100_000:
            raise ArithmeticError(('separation unresolved', box))
        mid = (i+j)//2
        for sub in [(i, mid), (mid, j)]:
            todo.append(tuple(sorted(box[:k]+(sub,)+box[k+1:])))
    return dict(unique_boxes=len(seen), leaf_count=len(margins),
                smallest_ratio=min(margins), rho=rho)


def simulate(r):
    """Independent binomial counts. No simulated null is used to choose a cut."""
    ref = raw(r)
    cases = []
    for n in (6_000_000, 20_000_000, 25_000_000, 30_000_000, BUDGET, 40_000_000):
        cases.append((n, 0, 0., 0.))
    for j in (3, 4, 5, 8):
        cases.append((BUDGET, j, 0., 0.))
    for dc in (-.00075, -.0001, -.000025, .000025, .0001, .00075):
        cases.append((BUDGET, 0, dc, 0.))
    for eta in (.0001, .0002):
        cases.append((BUDGET, 0, 0., eta))
    rows = []
    for i, (n, j, dc, eta) in enumerate(cases):
        alloc = np.rint(n*P).astype(int)
        np.testing.assert_allclose(alloc, n*P, atol=1.e-8, rtol=0)
        m = raw(np.r_[*rates(D, L, T, components=j, n=16)], dc)
        rng = np.random.default_rng([SEED, i])
        sample = 2*rng.binomial(alloc, (1+m)/2, (REPS, len(P)))/alloc-1
        stat = np.linalg.norm((sample-ref)*np.sqrt(P), axis=1)
        cut = RHO-eta-sqrt(2*log(1/ALPHA)/n)
        hits = int(np.count_nonzero(stat < cut))
        tail = .05/(2*len(cases))
        limits = [beta.ppf(tail, hits, REPS-hits+1) if hits else 0.,
                  beta.isf(tail, hits+1, REPS-hits) if hits < REPS else 1.]
        rows.append(dict(N=n, truth='DP' if j == 0 else f'GL{j}', dc=dc,
                         allowance_raw=eta, threshold=cut, rejects=hits,
                         population_distance=np.linalg.norm((m-ref)*np.sqrt(P)),
                         simultaneous_95=limits))
    return rows


def run():
    r = np.r_[*rates(D, L, T, n=16)]
    np.testing.assert_allclose(r, inverse(raw(r)), atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(r, np.r_[*rates(D, L, T, n=12)], atol=2.e-13, rtol=0.)
    V, info = grid()
    return dict(L=L, T=T, D=D.tolist(), weights=P.tolist(), sigma=10.,
                alpha=ALPHA, seed=SEED, repetitions=REPS, rates_DP=r.tolist(),
                raw_DP=raw(r).tolist(), grid=info, separation=separate(V, r),
                trials=simulate(r))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = run()
    if args.write:
        FILE.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    else:
        expected = json.loads(FILE.read_text(encoding='utf-8'))
        np.testing.assert_allclose(result['raw_DP'], expected['raw_DP'], atol=2.e-13, rtol=0.)
        assert [x['rejects'] for x in result['trials']] == [x['rejects'] for x in expected['trials']]
        assert result['separation']['rho'] == expected['separation']['rho']
    print(result['separation'])
    print([(x['N'], x['rejects']) for x in result['trials'][:6]])
