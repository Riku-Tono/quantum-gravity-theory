"""Longitudinal two-path dephasing. Lengths in um, times in s. No external data."""
from functools import lru_cache
from math import pi, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.special import erf, roots_legendre
from scipy.constants import G, hbar, c

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
K = 1e6*G*1e-28/hbar
R = 1e6*(3e-14/(4*pi*3500))**(1/3)
C7 = 23*c*(R*1e-6)**6*(4.7/7.7)**2/(4*pi)*1e42
N = 64
TAU = .001
VIB5 = .0030108755599647674


@lru_cache(None)
def radial(n):
    q, w = roots_legendre(n)
    x = 1+q
    return R*x, w*3*x**2*(1-3*x/4+x**3/16)


def kernel(r, width=10., components=0, n=8):
    """Exact directional average over a pair of uniform spheres, radial GL rule.
    components=0 is DP, positive integer gives the corresponding finite GL mixture.
    """
    h, w = radial(n)
    d = np.abs(np.asarray(r))[..., None]
    s = width
    if components == 0:
        def primitive(x):
            return x*erf(x/(2*s))+2*s/np.sqrt(pi)*np.exp(-(x/(2*s))**2)
        den = 2*d*h
        val = np.divide(primitive(d+h)-primitive(d-h), den,
                        out=np.broadcast_to(erf(h/(2*s))/h, den.shape).copy(), where=den!=0)
    else:
        z, weights = roots_legendre(components)
        val = 0.
        for b, coeff in zip(((z+1)/(4*s))**2, weights/(2*s*sqrt(pi))):
            q = 4*b*d*h
            f = np.divide(-np.expm1(-q), q, out=np.ones_like(q), where=q!=0)
            val = val + coeff*np.exp(-b*(d-h)**2)*f
    return K*np.sum(val*w, axis=-1)


def paths(L, n):
    # Integrands are even in ell. Gauss-Chebyshev over a half-exchange.
    return L*np.r_[1., np.cos(pi*(np.arange(n)+.5)/(2*n))]


def average(v, T):
    f = N*TAU/T
    return (1-f)*v[...,0]+f*v[...,1:].mean(axis=-1)


def basis(D,L,width=10.,components=0,n=8):
    """Return instant-rate arrays for stationary lobes and swap intervals."""
    if np.any(np.asarray(D) <= L+2*R) or L<=0 or width<=0:
        raise ValueError('invalid/nonphysical geometry')
    d = np.asarray(D,dtype=float)[...,None]
    ell = paths(L,n)
    f = lambda x: kernel(x,width,components,n)
    return f(0)-f(ell), f(d)-(f(d-ell)+f(d+ell))/2


def rates(D,L,T=5.,width=10.,components=0,n=8):
    a,u=basis(D,L,width,components,n)
    return average(a,T), average(u,T)


def environment(D,L,T=5.,vib10=VIB5,n=8):
    d=np.asarray(D,dtype=float)[...,None]
    ell=paths(L,n)
    if np.any(d<=L+2*R) or T*np.sin(pi/(2*N+2))**2 < TAU/2:
        raise ValueError('nonphysical geometry or overlapping swap')
    near,far=d-ell,d+ell
    H=C7*(near**-7-far**-7)
    J=7*C7*(near**-8-far**-8)
    cp=N*(1e-8*H[...,0])**2/(2*T)+(1e-7)**2*average(J**2,T)/16
    damp=(L/10)**2*(1-N*TAU/(2*T))
    vib=vib10*(L/10)**2
    local=.020*damp+vib+cp
    cross=.005*damp*2**(-(d[...,0]-10)/10)+vib-cp
    return local,cross


def yy(a,u,g,b,T,scale=1.,dc=0.,phase=0.):
    """Symmetric phase model. Optional remaining phase on the differential mode."""
    if np.any(g+1e-15<np.abs(b+dc)) or np.any(a+1e-12<np.abs(u)):
        raise ValueError('non-positive covariance')
    p=2*T*((a+u)*scale+g+b+dc)
    m=2*T*((a-u)*scale+g-b-dc)
    return (np.exp(-m)*np.cos(phase)-np.exp(-p))/2


def vibration(T, slope=4.):
    # Run as a standalone module to avoid confusion with path_prediction/model.py.
    sys.path.insert(0, str(HERE.parent/'path_exchange'))
    import model as exchange
    seq=exchange.make_sequence(N,TAU,kind='udd',T=T,eps=1e-7,jitter=1e-8)
    val=exchange.vib_variance(seq,exchange.Vibration(slope=slope))/(2*T)
    seq.release()
    exchange._FREQ.clear()
    return val
