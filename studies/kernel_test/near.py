"""Fixed three-Gaussian vs. DP benchmarks at the four v1.0.1 geometries.

Run from the repository root with Python 3.14, NumPy and SciPy. No files are
written unless --write is supplied. Lengths in um, rates in s^-1, times in s.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import kl_div
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "docs" / "novelty"))
sys.path.insert(0, str(HERE))
import compare as theory
import spatial

OUTPUT = HERE / "results" / "near.json"
N = 6_000_000
SPLIT = np.array([1, 1, 2, 2]) * 1_000_000
CAL = np.array([40_000, 40_000, 80_000, 80_000])
ALPHA = 0.05
SEED = 3012202602
REPS = 100_000
Q = (theory.A / theory.B)**2


def inputs(n):
    """Rows in A left, A right, B left, B right order. Columns in reference CSV."""
    with (ROOT / "studies/sigma_zero/results/settings.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    l, d, p, m, x, y = np.array([[float(r[k]) for k in
        ("L_um", "D_um", "P", "M", "XX", "YY")] for r in rows]).T
    np.testing.assert_array_equal(l, [5.5, 5.5, 7.75, 7.75])
    np.testing.assert_array_equal(d, [18.5, 21, 18.75, 21])
    # The only distinction between the two fixed models is the integration
    # over inverse widths. Do not fit any parameters to these four settings.
    rates = []
    for k in (3, n):
        f = theory.average_kernel(theory.SIGMA, n, terms=k)
        rates.append(np.array([theory.rates(f, D, L, n) for D, L in zip(d, l)]).T * theory.K)
    # Third model for a separate control: same local attenuation, zero u.
    rates.append([rates[1][0], np.zeros_like(l)])
    a, u = np.array(rates).transpose(1, 0, 2)
    env = np.array([p, m]) / theory.T
    np.testing.assert_allclose(means(a[1], u[1], env * 5, 5), [x, y], atol=2e-12, rtol=0)
    if np.any(np.abs(u) > a) or np.any(env <= 0):
        raise ValueError("covariance")
    return a, u, env


def means(a, u, pm, t):
    p, m = pm
    low = np.exp(-m - 2*t*(a-u))
    high = np.exp(-p - 2*t*(a+u))
    return np.array([(low+high)/2, (low-high)/2])


def power_bound(kl):
    return brentq(lambda b: kl_div(b, ALPHA) + kl_div(1-b, 1-ALPHA) - kl, ALPHA, 1)


def ratio_terms(a,u,env):
    """Absolute linear / positive linear terms in the all-time majorants."""
    p, m = env
    r = np.array([m + 2*(a[:2]-u[:2]), p + 2*(a[:2]+u[:2])])
    rmin = r.min(axis=(0, 1))
    s = abs(r[1]-r[0]).max(axis=0)/2
    if np.any(rmin <= 0):
        raise ValueError("decay rates must be positive")
    return np.vstack([abs(r[:, 1]-r[:, 0])/r.min(axis=1), s/rmin,
                      abs(a[1]-a[0])/rmin, abs(u[1]-u[0])/rmin])


def bounds(a, u, env, endpoints=None):
    """Analytical KL majorants for every t>0, evaluated numerically."""
    terms = ratio_terms(a,u,env) if endpoints is None else np.max(endpoints,axis=0)
    dr1,dr2,s,da,du = terms
    dy = (dr1+dr2)/(2*math.e)
    ymax = s/math.e
    dx_std = math.sqrt(2)*da + math.sqrt(6)*du*s
    if np.any(ymax >= 1):
        raise ValueError("bound not applicable")
    kl = np.array([dx_std**2, dy**2/(1-ymax**2)])/2
    fixed = float(kl.max(axis=0) @ SPLIT)
    free = float(kl.max()*N)
    # Numerical spot check of the all-time inequalities, not their proof.
    t = np.geomspace(1e-3, 100, 2001)[:, None, None]
    m0, m1 = means(a[:2], u[:2], env[:,None,None,:]*t, t).transpose(2,0,1,3)
    p0, p1 = (1+m0)/2, (1+m1)/2
    actual = kl_div(p1,p0) + kl_div(1-p1,1-p0)
    if not np.all(actual <= kl[:,None,:]+1e-14):
        raise ArithmeticError("KL bound")
    required = float(kl_div(.9,ALPHA)+kl_div(.1,1-ALPHA))
    return dict(XX_YY_KL_per_shot=kl.tolist(), fixed_KL=fixed, fixed_power=power_bound(fixed),
                free_KL=free, free_power=power_bound(free), required_KL_90=required,
                necessary_n_90_free=N*required/free, necessary_n_90_fixed=N*required/fixed)


def variable_exchange(a,u,env):
    """Allow all swap fractions; keep only the common white floor in the KL bound."""
    endpoints = []
    L = np.array([5.5,5.5,7.75,7.75])
    D = np.array([18.5,21.,18.75,21.])
    for frac in (0.,1.):
        scale = (L/10)**2 * (1-frac/2)
        base = 2*scale*(.020 + np.array([[1.],[-1.]])*.005*2**(-(D-10)/10))
        kernels = [theory.average_kernel(10.,32,terms=k) for k in (3,32)]
        aa,uu = np.array([[theory.rates(f,d,l,32,frac) for l,d in zip(L,D)]
                           for f in kernels]).transpose(2,0,1)*theory.K
        endpoints.append(ratio_terms(aa,uu,base))
    # Confirm a practical time change with finite 1 ms exchanges.
    t = 2.5
    vib = spatial.vibration(t)
    g,c = np.array([spatial.environment(d,l,t,vib,16) for l,d in zip(L,D)]).T
    aa,uu = np.array([[spatial.rates(d,l,t,10.,k,16) for l,d in zip(L,D)]
                       for k in (3,0)]).transpose(2,0,1)
    physical = test(aa,uu,2*np.array([g+c,g-c]),[t]*4,4)
    return dict(bounds=bounds(a,u,env,endpoints), vibration_10=vib, physical=physical)


def single(a, u, env, i, t):
    """A deterministic lower-tail test on one YY count, including discreteness."""
    y = means(a[:2, i], u[:2, i], env[:, i]*t, t)[1]
    null, alt = (1+y)/2
    if alt >= null:
        raise ValueError("unexpected orientation")
    cut = int(binom.ppf(ALPHA, N, null))-1
    if not (binom.cdf(cut, N, null) <= ALPHA <= binom.cdf(cut+1, N, null)):
        raise ValueError("threshold")
    return dict(site=i, seconds=t, YY=y.tolist(), cut=cut,
                size=float(binom.cdf(cut, N, null)), power=float(binom.cdf(cut, N, alt)))


def time_choice(a, u, env):
    def proxy(t, i):
        y0, y1 = means(a[:2, i], u[:2, i], env[:, i]*t, t)[1]
        return -(y0-y1)/math.sqrt(1-y0*y0)
    times = []
    for i in range(4):
        sol = minimize_scalar(proxy, args=(i,), method="bounded", bounds=(0.1, 20))
        if not sol.success:
            raise ArithmeticError("time search failed")
        times.append(round(float(sol.x), 3))
    return times


def llr(n, k, m0, m1):
    """Log likelihood ratio based on counts conditional on axis allocations."""
    return k*np.log1p((m1-m0)/(1+m0)) + (n-k)*np.log1p((m0-m1)/(1-m0))


def simulate(a, u, env, ts, plan, model, sample):
    """Paired known-reference and plug-in tests, using the same shots."""
    size = REPS - int(sample == 0)
    gen = np.random.default_rng([SEED, 0, plan, sample])
    scores = np.zeros((3, size))
    for i, (t, n, m) in enumerate(zip(ts, SPLIT, CAL)):
        pm = env[:, i]*t
        ph = pm[:, None]*gen.chisquare(m-1, (2, size))/(m-1)
        sign = np.sign(ph[1]-ph[0])
        py = (1+np.exp(-abs(ph[1]-ph[0])))/2
        ny = gen.binomial(n, py)
        count = np.array([n-ny, ny])
        mu = means(a[:2, i], u[:2, i], pm[:, None], t)
        k = gen.binomial(count, (1+mu[:, model, None])/2)
        scores[0] += llr(count, k, mu[:, 0, None], mu[:, 1, None]).sum(axis=0)
        m0, m1 = [means(a[j, i], u[j, i], ph, t) for j in range(2)]
        scores[1] += llr(count, k, m0, m1).sum(axis=0)
        signed = k[1] + np.where(sign > 0, k[0], count[0]-k[0])
        s0, s1 = [sign*(1-py)*x + py*y for x, y in (m0, m1)]
        scores[2] += llr(n, signed, s0, s1)
    return scores


def test(a, u, env, ts, plan):
    ref, h0, h1 = [simulate(a, u, env, ts, plan, model, j)
                   for j,model in enumerate((0,0,1))]
    # 95,000th (one-based) of 99,999 continuous null scores.
    cut = np.partition(ref, 94999, axis=1)[:, 94999]
    return dict(seconds=ts, tests={name: dict(cut=c, size_count=int((x>c).sum()),
                power_count=int((y>c).sum())) for name,c,x,y in zip(
                ("known", "estimated", "compressed"), cut, h0, h1)})


def allocation(a, u, env):
    """Delta-method allocation for contrast C under the nominal DP model."""
    x, y = means(a[1], u[1], env * 5, 5)[:, 1::2]
    sx = np.abs(y)*np.sqrt(1-x*x)/(x*x-y*y)
    sy = np.abs(x)*np.sqrt(1-y*y)/(x*x-y*y)
    weight = (sx+sy)*[1, Q]
    na = int(round(N*weight[0]/weight.sum()))
    return [na, N-na], (sx/(sx+sy)).tolist()


def contrast(a, u, env, design, model, sample, dc):
    """At shared D=21 only. The residual dc is quoted at L=A in s^-1."""
    rep = REPS - int(sample in (0,10))
    rng = np.random.default_rng([SEED, 1, design, sample])
    alloc, px = allocation(a, u, env)
    total = np.zeros(rep)
    ideal = np.zeros(rep)
    bad = np.zeros(rep, dtype=bool)
    for j, (i, scale) in enumerate([(1, -1), (3, Q)]):
        n, cal = (alloc[j], 2*CAL[i]) if design else (SPLIT[i], CAL[i])
        pm = env[:, i]*5
        ph, mh = pm[:, None]*rng.chisquare(cal-1, (2, rep))/(cal-1)
        pxx = px[j] if design else (1-np.exp(-abs(ph-mh)))/2
        nx = rng.binomial(n, pxx, size=rep)
        count = np.array([nx, n-nx])
        shifted = pm + np.array([10., -10.])*dc/abs(scale)
        if shifted.min() <= 0:
            raise ValueError("invalid residual")
        mu = means(a[model, i], u[model, i], shifted, 5)
        k = rng.binomial(count, (1+mu[:, None])/2)
        x, y = 2*k/np.maximum(count, 1)-1
        bad |= (count.min(axis=0) <= 0) | (x <= abs(y))
        logged = np.log((np.where(bad,1,x+y))/(np.where(bad,1,x-y)))
        total += scale*(logged-(ph-mh))/20
        ideal += scale*(logged-(pm[0]-pm[1]))/20
        true = (math.log((mu[0]+mu[1])/(mu[0]-mu[1]))-(pm[0]-pm[1]))/20
        np.testing.assert_allclose(true, u[model, i]+dc/abs(scale), atol=1e-15, rtol=0)
    # A failed logarithm should prompt a redesign, never silent postselection.
    if bad.any():
        raise ArithmeticError(f"invalid contrast shots in {bad.sum()} campaigns")
    return total, ideal


def evaluate_contrast(a, u, env, design):
    def draw(model, sample, dc=0.):
        return contrast(a, u, env, design, model, sample, dc)
    c = Q*u[:,3]-u[:,1]
    if not c[0]>c[1]>c[2]:
        raise ValueError("unexpected ordering")
    low = np.partition(draw(0,0)[0], 4999)[4999]
    high = np.partition(draw(2,10)[0], 94999)[94999]
    runs = []
    for j, dc in enumerate((0., -.00075, .00075)):
        for model in range(3):
            values, ideal = draw(model, 1+j*3+model, dc)
            runs.append(dict(model=model, dc=dc, mean=values.mean(), sd=values.std(ddof=1),
                sd_known=ideal.std(ddof=1), reject_three=int((values<low).sum()),
                reject_L2=int((values>high).sum())))
    n, px = allocation(a,u,env) if design else (SPLIT[1::2].tolist(), "randomized by calibration")
    return dict(N=n, x_probability=px, calibration=(CAL[1::2]*(1+design)).tolist(),
                true_C=c.tolist(), lower_cut=low, upper_cut=high, runs=runs)


def run():
    a, u, env = inputs(32)
    for x,y in zip((a,u,env), inputs(16)):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-11)
    times = time_choice(a,u,env)
    plans = [[5.]*4, [2.5]*4, [10.]*4, times]
    return dict(seed=SEED, reps=REPS, reference=REPS-1, a=a[:2].tolist(), u=u[:2].tolist(),
                env_rates=env.tolist(), bounds=bounds(a,u,env),
                single=[single(a,u,env,i,t) for i in range(4) for t in [5., times[i]]],
                original=[test(a,u,env,t,i) for i,t in enumerate(plans)],
                contrast=[evaluate_contrast(a,u,env,i) for i in (0,1)],
                variable_exchange=variable_exchange(a,u,env))


def compare_replay(x, y):
    if isinstance(x, dict):
        if x.keys()!=y.keys():
            raise ValueError("different fields")
        for key in x:
            compare_replay(x[key], y[key])
    elif isinstance(x, list):
        for v,w in zip(x,y,strict=True):
            compare_replay(v,w)
    elif isinstance(x,float):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)
    elif x!=y:
        raise ValueError((x,y))


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--write"]):
        raise SystemExit("usage: near.py [--write]")
    result = run()
    if sys.argv[1:]:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    else:
        compare_replay(result,json.loads(OUTPUT.read_text(encoding="utf-8")))
    print("Validated near-geometry benchmarks", OUTPUT)
