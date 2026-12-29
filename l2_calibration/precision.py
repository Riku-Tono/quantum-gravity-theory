"""Independent auxiliary reference. Contains no DP law or sigma estimator."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from functools import lru_cache

# A phase monitor returns P,M = half variances of phase sum and difference.
def terms(p,m,c,T=5.):
    lam=2*T*c
    if not (min(p,m,p+lam,m-lam)>0 and T>0):
        raise ValueError("phase covariance is not positive")
    return np.array([p+lam,-m+lam,-p,m])/(4*T)

def from_records(active,blank,T=5.):
    """Use paired radians, shape (cycles, windows, two phases), each sample used once."""
    active=np.asarray(active,float)
    blank=np.asarray(blank,float)
    if active.shape!=blank.shape or active.ndim!=3 or active.shape[-1]!=2 or min(active.shape[:2])<1 or active.shape[1]<2:
        raise ValueError("need matched arrays of paired auxiliary phases")
    if not (np.isfinite(active).all() and np.isfinite(blank).all() and T>0):
        raise ValueError("invalid phase pair")
    def estimate(v):
        a,b=v[:,:,0],v[:,:,1]
        return (np.var(a+b,axis=1,ddof=1)-np.var(a-b,axis=1,ddof=1))/(8*T)
    return float(np.mean(estimate(active)-estimate(blank)))

def sd_stationary(p,m,c,k,count):
    return np.linalg.norm(terms(p,m,c))*np.sqrt(2/(k*(count-1)))

def error_cdf(x,p,m,c,k,count,stop=16.):
    """CDF of c_hat - c, fixed background, no bias. Fourier inversion."""
    nu=k*(count-1)
    if nu<40:
        raise ValueError("not the intended calibration design")
    t=terms(p,m,c)
    sd=np.linalg.norm(t)*np.sqrt(2/nu)
    w=t/(nu*sd)
    z=x/sd
    def integrand(u):
        if u==0:
            return -z
        ph=-1j*u*(z+c/sd)-nu/2*np.log1p(-2j*u*w).sum()
        return np.exp(ph).imag/u
    val,err=quad(integrand,0.,stop,epsabs=2.e-11,epsrel=2.e-11,limit=250)
    if err>1.e-8:
        raise ArithmeticError("quadrature failed")
    return float(np.clip(.5-val/np.pi,0.,1.))

def coverage(neg,pos,p,m,c,k,count,bias=0.):
    """P(neg <= c - (c_hat + bias) <= pos), neg signed negative."""
    return (error_cdf(-neg-bias,p,m,c,k,count)-error_cdf(-pos-bias,p,m,c,k,count))

def sizing(neg,pos,p,m,c,k=100,reserve=0.,target=.95):
    """Stationary reference sizing. Check both endpoints of the stated bias range."""
    if neg>=0 or pos<=0 or not 0<=reserve<min(-neg,pos):
        raise ValueError("systematic budget exhausts tolerance")
    def value(n):
        return min(coverage(neg,pos,p,m,c,k,n,b) for b in {-reserve,reserve})
    lo,hi=1,2
    while value(hi)<target:
        lo,hi=hi,hi*2
        if hi>20000:
            raise ValueError("increase search limit")
    while lo+1<hi:
        mid=(lo+hi)//2
        if value(mid)>=target:
            hi=mid
        else:
            lo=mid
    return dict(raw_A=c,neg_A=neg,pos_A=pos,reserve=reserve,per_arm_cycle=hi,
                extra_windows=2*k*hi,at_m=value(hi),at_previous=value(hi-1) if hi>2 else None,
                sd=sd_stationary(p,m,c,k,hi),added_h=2*k*(hi*5+60)/3600)
