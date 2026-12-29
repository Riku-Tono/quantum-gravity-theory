"""Paired, independent on/off phase calibration of a fixed signed L^2 term."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import beta
from functools import lru_cache

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"drift_study"))
import drift as d

OUT=HERE/"results"
SIGMAS=(9.9,10.,10.1)
RAWS=(-.00075,0.,.00075)
PLAN=d.Case(plan="large",cut=d.Case().threshold)
K=PLAN.cycles
T=d.ph.T
SCALE=(d.pp.B/d.pp.A)**2
LAM=2*T*np.array([1.,1.,SCALE,SCALE,SCALE,SCALE])
CHUNK=160
CUT=PLAN.threshold
SITE=1  # independent A, D=21 um reference at the end of each cycle
LAYOUT=d.timing(PLAN)
NY,NX=d.split_counts(PLAN)
HARDWARE=d.equipment()
FACTORS=np.stack([d.intrinsic(s) for s in SIGMAS])

def hardware(i,level):
    dv,dj,dw,df=level
    fg,v,fd,j,w,_,_,vj=HARDWARE[i]
    j2=(1+dj)**2
    return fg*(1+df)+(v+vj*(j2-1))*(1+dv)**2, fd*(1+df)+j*j2+w*(1+dw)**2

def end_times(m):
    """Two sequential controls after the former last block, then reset next cycle."""
    extra=2*(PLAN.overhead+m*T) if m else 0.
    old=LAYOUT[1][-1]["end_s"]
    return dict(m=m,additional_windows=2*K*m,all_cal=300000+2*K*m,
                extra_h=K*extra/3600,cycle_h=(old+extra)/3600,
                days=K*(old+extra)/d.DAY)

def monitor(end,c,m,rng):
    """Blank and active, alternated in order by cycle. No YY, XX, or sigma input."""
    if m<2:
        raise ValueError("need m>=2 per arm per cycle")
    df=m-1
    n=end.shape[1]
    active=(np.arange(K)%2==0)[None,:]
    value=np.zeros((n,K))
    bad=np.zeros(n,bool)
    gap=PLAN.overhead/d.DAY
    h=T*m/d.DAY
    for on in (active,~active):
        # Brownian level, exact mean over an exposure and its end via a bridge.
        start=end+PLAN.q*np.sqrt(gap)*rng.standard_normal(end.shape)
        step=PLAN.q*np.sqrt(h)*rng.standard_normal(end.shape)
        avg=start+.5*step+PLAN.q*np.sqrt(h/12)*rng.standard_normal(end.shape)
        end=start+step
        p,v=hardware(SITE,avg)
        p+=on*(2*T*c)
        v-=on*(2*T*c)
        bad|=((p<=0)|(v<=0)|(avg<=-1).any(axis=0)).any(axis=1)
        hp=p*rng.chisquare(df,p.shape)/df
        hv=v*rng.chisquare(df,v.shape)/df
        value+=np.where(on,1.,-1.)*(hp-hv)
    return value.mean(axis=1)/(4*T),bad

def generate(n,raw,seed,arms=(),which=(0,1,2)):
    """Each row is a complete campaign. Common nuisance draws across sigma scenarios."""
    if PLAN.carry!=0 or PLAN.rho!=1 or PLAN.slope!=0 or PLAN.moment or PLAN.order!="bracket":
        raise ValueError("derivation requires the original reset and shared calibration")
    # Separate streams keep the signal independent of the number of monitor windows.
    rng=np.random.default_rng([seed,0])
    aux={m:np.random.default_rng([seed,1,m]) for m in arms}
    _,rows,chol,_,ids,main,_=LAYOUT
    data=np.empty((n,len(which),6,2))
    invalid=np.zeros(n,bool)
    hats={m:np.empty(n) for m in arms}
    bad_aux={m:np.empty(n,bool) for m in arms}
    for start in range(0,n,CHUNK):
        sl=slice(start,min(n,start+CHUNK))
        b=sl.stop-start
        systematic=d.SD[:,None,None]*rng.standard_normal((4,b,1))
        dist=d.DIST[:,None,None]*rng.standard_normal((4,b,1))
        phase=d.PHASE[:,None,None]*rng.standard_normal((4,b,1))
        # Last row is the instantaneous state at the end of the previous routine.
        walk=((PLAN.q*chol)@rng.standard_normal((4,len(chol),b*K))).reshape(4,len(chol),b,K)
        for i in range(4):
            lp=lm=0.
            for ix in ids[i]:
                levels=walk[:,ix]+systematic
                p,v=hardware(i,levels)
                p+=HARDWARE[i,5]*dist[i]
                v+=HARDWARE[i,6]*dist[i]
                invalid[sl]|=((p<=0)|(v<=0)|(levels<=-1).any(axis=0)).any(axis=1)
                df=rows[ix]["windows"]-1
                lp=lp+d.cal_log(p,df,.5,rng)
                lm=lm+d.cal_log(v,df,.5,rng)
            levels=walk[:,main[i]]
            p,v=hardware(i,levels)
            p+=LAM[i]*raw
            v-=LAM[i]*raw
            invalid[sl]|=((p<=0)|(v<=0)|(levels<=-1).any(axis=0)).any(axis=1)
            low=np.exp(-v)*np.cos(phase[i])
            high=np.exp(-p)
            fp,fm=np.exp(lp),np.exp(lm)
            for a,j in enumerate(which):
                # Slots 0,1 = A, 2,3 = moving B, 4,5 = stationary B.
                for z in ((0,) if i<2 else (0,2)):
                    l,h=FACTORS[j,i,z:z+2]
                    plus,minus=low*l,high*h
                    yy=(2/NY[i])*rng.binomial(NY[i],.5+.25*(plus-minus))-1.
                    xx=(2/NX[i])*rng.binomial(NX[i],.5+.25*(plus+minus))-1.
                    data[sl,a,i+z,0]=(.5*fm*(xx+yy)).mean(axis=1)
                    data[sl,a,i+z,1]=(.5*fp*(xx-yy)).mean(axis=1)
        for m in arms:
            hats[m][sl],bad_aux[m][sl]=monitor(walk[:,-1],raw,m,aux[m])
    return data,invalid,hats,bad_aux

def scores(pair,cal):
    # Calibration corrects the recorded intensities, it never changes shot probabilities.
    mult=np.exp(np.asarray(cal)[...,None]*LAM)
    return pair[...,0]/mult-pair[...,1]*mult

def events(pair,cal,sigma,bad):
    z=scores(pair,cal)
    hat=d.est.invert_scores(z[:,:2],d.pp.A,d.pp.DA)
    f=d.mapping()(hat)
    c0=d.pp.contrast(f,z[:,4:6])
    c1=d.pp.contrast(f,z[:,2:4])
    valid=(~bad)&np.isfinite(hat+c0+c1)
    move=(c1>CUT)&valid
    acc=(np.abs(hat-sigma)<=.01*sigma)&valid
    return ((c0>CUT)|~valid,move,acc,move&acc),hat-sigma,valid

def metrics(pair,cal,sigma,bad,family=1):
    e,err,valid=events(pair,cal,sigma,bad)
    n=len(err)
    out=dict(n=n,invalid=int((~valid).sum()),family=family)
    for key,v in zip(("fp","power","accuracy","both"),e):
        k=int(v.sum())
        out[key+"_count"]=k
        out[key]=k/n
        if key!="both":
            out[key+"_bound"]=d.limits(k,n,.05/(3*family))[int(key=="fp")]
    out.update(bias_um=err[valid].mean(),sd_um=err[valid].std(),
               abs95_um=np.quantile(np.abs(err[valid]),.95))
    out["passed"]=bool(out["fp_bound"]<=.05 and out["power_bound"]>=.90 and out["accuracy_bound"]>=.95)
    return out

def setup():
    d.est.inverse_table(d.pp.A,d.pp.DA)
    d.mapping()
