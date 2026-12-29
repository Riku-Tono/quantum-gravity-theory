"""Two-distance inference from signed correlations. Unit of length: um."""
from functools import lru_cache
import numpy as np
from scipy.stats import binom, chi2
from scipy.optimize import brentq

from physics import T, rates, moments, score, node, invert_node

DPAIR = (18.5,21.)
S = np.array([1.,-1.])


@lru_cache(None)
def inverse_table(L,distances):
    """Only interpolate where the intrinsic zero lies between the settings."""
    d=np.asarray(distances)
    s=np.linspace(*[invert_node(di,L) for di in d],1001)
    # vectorised in small blocks to limit memory use
    us=np.vstack([rates(d[None,:],L,part[:,None])[1] for part in np.array_split(s,16)])
    h=np.sinh(2*T*us)
    ratio=h[:,0]/(h[:,0]-h[:,1])
    if not np.all(np.diff(ratio)>0) or abs(ratio[0])+abs(ratio[-1]-1)>1e-9:
        raise ValueError("non-monotone branch")
    return ratio,s


def invert_scores(z,L=5.5,distances=DPAIR):
    z=np.asarray(z)
    ok=(z[...,0]>0)&(z[...,1]<0)
    ratio=z[...,0]/np.where(ok,z[...,0]-z[...,1],1.)
    return np.where(ok,np.interp(ratio,*inverse_table(L,tuple(distances))),np.nan)


def joint_sign_rejection(k,n,ph,mh,m):
    """Both signs required. Each one-sided test spends .025 on nuisance, .025 on counts.

    Oriented null s*u<=0. Under the null the two DP visibility factors are
    ordered, and each is at most one. Maximize over a calibration rectangle.
    Calibration independent of signal. The joint null is a union.
    """
    lo,hi=(m-1)/chi2.ppf([.9875,.0125],m-1)
    small=np.where(S>0,mh,ph)
    large=np.where(S>0,ph,mh)
    cap=(np.exp((1-lo)*small)-np.exp((1-hi)*large))/(2*np.exp(np.maximum(mh,ph)))
    successes=np.where(S>0,k,n-k)
    return (binom.sf(successes-1,n,(1+cap)/2)<=.025).all(axis=1)


def simulate(L,total,cal=1000,*,ds=DPAIR,sigma=10.,reps=60000,seed=42729,
             test=False,residual_c=0.,residual_phase=0.,**kw):
    """Entire experiments, counting non-bracketing outcomes as failures.
    The phase-sum and phase-difference calibration samples are independent in
    the symmetric Gaussian model. cal denotes the number of paired windows per D.
    """
    if total%2 or total<2 or cal<2:
        raise ValueError("need even total and at least two calibration windows")
    rng=np.random.default_rng(seed)
    z=moments(np.array(ds),L,sigma,**kw)
    P,M=z["P"],z["M"]
    # A systematic difference between the device and its independent reference.
    if (P+2*T*residual_c<0).any() or (M-2*T*residual_c<0).any():
        raise ValueError("unphysical true rates")
    p=(z["XX"]-z["YY"])*np.exp(-2*T*residual_c)
    d=(z["XX"]+z["YY"])*np.exp(2*T*residual_c)*np.cos(residual_phase)
    ph,mh=rng.chisquare(cal-1,size=(2,reps,2))/(cal-1)*np.stack([P,M])[:,None,:]
    mu,top=score((d-p)/2,(d+p)/2,ph,mh)
    n=total//2
    k=rng.binomial(n,(1+mu)/2)
    result=invert_scores(np.exp(top)*(2*k/n-1),L,ds)
    ok=np.isfinite(result)
    e=result-sigma
    info=dict(L_um=L,D_left=ds[0],D_right=ds[1],true_sigma=sigma,
              cal_per_D=cal,total_trials=total,repetitions=reps,seed=seed,
              c_shift_per_s=residual_c,phase_error_rad=residual_phase,
              bracket=float(ok.mean()),p_abs_050=float((np.abs(e)<=.5).mean()),
              p_abs_010=float((np.abs(e)<=.1).mean()),
              median_valid=float(np.nanmedian(result)),sd_valid=float(np.nanstd(result)),
              p025_valid=float(np.nanquantile(result,.025)),p975_valid=float(np.nanquantile(result,.975)))
    if test:
        reject=joint_sign_rejection(k,n,ph,mh,cal)
        info.update(sign_power=float(reject.mean()),
                    both_signs_and_050=float((reject&(np.abs(e)<=.5)).mean()),
                    both_signs_and_010=float((reject&(np.abs(e)<=.1)).mean()))
    return info


def systematic(L=5.5,ds=DPAIR,shift=0.,phase=0.,d_error=0.,l_error=0.):
    """Infinite signal and calibration samples, with residual transfer errors."""
    true=np.asarray(ds)+d_error
    z=moments(true,L+l_error)
    # True environment, but with additive cross rate excluded from reference.
    p=(z["XX"]-z["YY"])*np.exp(-2*T*shift)
    m=(z["XX"]+z["YY"])*np.exp(2*T*shift)*np.cos(phase)
    mu,top=score((m-p)/2,(m+p)/2,z["P"],z["M"])
    return float(invert_scores(mu*np.exp(top),L,ds))
