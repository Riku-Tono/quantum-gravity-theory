"""Block simulation of an interleaved A/B campaign. Time in days, lengths in um."""
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.stats import beta
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "calibration_spec"), str(ROOT / "path_prediction")]
import spec as s
import model as pp
import physics as ph
import estimate as est

OUT = Path(__file__).resolve().parent / "results"
SITES = ("A_left","A_right","B_left","B_right")
DAY = 86400.
PLANS = {"base": pp.PRIMARY, "large": pp.PLANS[-1]}
with (ROOT/"path_prediction/results/thresholds.csv").open(encoding="utf-8") as f:
    CUTS = {tuple(int(row[k]) for k in ("NA","mA","NB","mB")):float(row["critical"])
            for row in csv.DictReader(f)}
SD = np.array([.020, .004, .010, .050])  # log13 half, vib/jitter/position/floor
DIST = np.array([.035,.035,.005,.005])
PHASE = np.array([.015,.015,.025,.025])

@dataclass(frozen=True)
class Case:
    plan: str = "base"
    order: str = "bracket"
    cycles: int = 100
    q: float = .03             # four independent walks, shared between sites
    overhead: float = 60.     # seconds before every visit
    rho: float = 1.           # correlation of persistent A vs B calibration offsets
    static: float = 1.        # 1 = half tolerance from log13
    sigma: float = 10.
    slope: float = 0.         # relative jitter amplitude drift per day
    carry: float = 0.         # fraction of final stochastic error retained next cycle
    dc: float = 0.            # uncalibrated s^-1 at A, scaled by L^2
    cut: float = 0.           # 0 means original frozen cut
    moment: bool = False       # sensitivity to within-block mean square drift

    @property
    def threshold(self):
        return self.cut or CUTS[PLANS[self.plan]]

def timeline(x):
    """Return one complete repeating cycle. Each block uses contiguous 5 s windows."""
    a,ma,b,mb = PLANS[x.plan]
    K=x.cycles
    if K<1 or any(n % K for n in (a//2,ma,b//2,mb)):
        raise ValueError("choose an exact divisor for all sites")
    ref=[ma//K]*2+[mb//K]*2
    main=[a//2//K]*2+[b//2//K]*2
    ids=list(range(4))
    if x.order=="front":
        seq=[(i,"cal",ref[i]) for i in ids]+[(i,"main",main[i]) for i in ids]
    elif x.order=="local":
        seq=[v for i in ids for v in [(i,"cal",ref[i]),(i,"main",main[i])]]
    elif x.order=="bracket":
        if any(n%2 for n in ref):
            raise ValueError("need two equal calibration blocks per site")
        seq=[v for i in ids for v in [(i,"cal",ref[i]//2),(i,"main",main[i]),(i,"cal",ref[i]//2)]]
    else:
        raise ValueError(x.order)
    t=0.
    rows=[]
    for i,role,n in seq:
        t+=x.overhead
        if n<2:
            raise ValueError("block too short")
        start=t
        t+=ph.T*n
        rows.append(dict(site=SITES[i],i=i,role=role,windows=n,start_s=start,end_s=t,mid_s=(t+start)/2))
    return rows

def timing(x):
    rows=timeline(x)
    duration=rows[-1]["end_s"]/DAY
    mid=np.array([v["mid_s"]/DAY for v in rows])
    length=np.array([v["windows"]*ph.T/DAY for v in rows])
    # Average Brownian level of non-overlapping blocks. Diagonal = start+h/3.
    cov=np.minimum.outer(mid,mid)-np.diag(length/6)
    ids=[[j for j,r in enumerate(rows) if r["i"]==i and r["role"]=="cal"] for i in range(4)]
    main=[j for j,r in enumerate(rows) if r["role"]=="main"]
    diff=np.zeros((4,len(rows)))
    for i,j in enumerate(main):
        diff[i,ids[i]]=1/len(ids[i])
        diff[i,j]=-1
    V=diff@cov@diff.T
    sd=np.sqrt(V.diagonal())
    gap=(mid[main[2]]-mid[main[0]])*24
    separation=max(abs(mid[j]-mid[m]) for i,m in enumerate(main) for j in ids[i])
    meta=dict(cycle_h=duration*24,days=duration*x.cycles,AL_BL_h=gap,BL_next_AL_h=duration*24-gap,
              centroid_lag_h=float(abs(diff@mid).max()*24),max_ref_gap_h=separation*24,
              corr_AL_BL=V[0,2]/sd[0]/sd[2],
              **{"sd_"+label:val*x.q/np.sqrt(x.cycles) for label,val in zip(SITES,sd)})
    # Last element = instantaneous level before the reset, used only for partial resets.
    aug=np.block([[cov,mid[:,None]],[mid[None,:],np.array([[duration]])]])
    return meta, rows, np.linalg.cholesky(aug), mid, ids, main, V

@lru_cache(None)
def equipment():
    co=[]
    for L,ds in s.POINTS.values():
        d=np.array(ds)
        c=s.channels(d,L)
        a,b=s.pm(d+.0001,L),s.pm(d-.0001,L)
        co.extend(zip(2*ph.T*(c["floor_g"]+c["floor"]),4*ph.T*c["vib"],
                      2*ph.T*(c["floor_g"]-c["floor"]),4*ph.T*c["cp_jitter"],
                      4*ph.T*c["cp_position"],(a[0]-b[0])/.0002,(a[1]-b[1])/.0002,
                      np.full(2,4*ph.T*(L/10)**2*s.VJ*s.BASE.jitter**2*s.BASE.vib**2)))
    return np.array(co)

def split_counts(x):
    # Pre-set basis counts using the *nominal* environment. No future data.
    r=equipment()
    frac=np.maximum(.005, .5*(1-np.exp(-abs(r[:,0]+r[:,1]-r[:,2:5].sum(axis=1)))))
    n=np.array([v["windows"] for v in timeline(x) if v["role"]=="main"])
    nx=np.maximum(1,np.rint(n*frac).astype(int))
    if (nx>=n).any():
        raise ValueError("too few YY shots")
    return n-nx,nx

@lru_cache(None)
def intrinsic(sigma):
    delta=ph.node(pp.B,sigma)-ph.node(pp.A,sigma)
    out=[]
    for L,d in s.POINTS.values():
        def factors(shift):
            a,u=ph.rates(np.asarray(d)+shift,L,sigma)
            return np.exp(-2*ph.T*(a-u)),np.exp(-2*ph.T*(a+u))
        lo,hi=factors(0.)
        l0,h0=factors(delta if L==pp.B else 0.)
        out.extend(zip(lo,hi,l0,h0))
    return np.array(out)

@lru_cache(None)
def mapping():
    return pp.make_map()

def draw_walk(x,rng,n,chol,mid):
    """Shape (4 channels, visits, n repetitions*K cycles). Reset at cycle boundaries."""
    K=x.cycles
    m=len(mid)
    if x.q:
        mat=chol if x.carry else chol[:-1,:-1]
        levels=(x.q*mat)@rng.standard_normal((4,len(mat),n*K))
        if x.carry:
            tails=levels[:,-1,:].reshape(4,n,K)
            start=lfilter([0,x.carry],[1,-x.carry],tails,axis=-1)
            levels=levels[:,:-1,:]+start.reshape(4,1,n*K)
    else:
        levels=np.zeros((4,m,n*K))
    if x.slope:
        levels[1]+=x.slope*mid[:,None]
    return levels

def cal_log(v,df,w,rng):
    # E[H]=v and Var(H)=2v²/df. Cancel first finite-df bias in exp(w*H).
    h=(w/df)*v*rng.chisquare(df,v.shape)
    return h-h*h/(df+2)

def readout(lo,hi,p,m,ny,nx,rng):
    """lo = XX+YY, hi = XX-YY. Reweight measured means using the two references."""
    y=(2/ny)*rng.binomial(ny,.5+.25*(lo-hi))-1
    z=(2/nx)*rng.binomial(nx,.5+.25*(lo+hi))-1
    return (.5*(m+p)*y+.5*(m-p)*z).mean(axis=1)

def sample(x,rng,n,layout):
    meta,rows,chol,mid,ids,main,_=layout
    K=x.cycles
    ny,nx=split_counts(x)
    common=rng.standard_normal((4,n,1))
    other=x.rho*common+np.sqrt(1-x.rho**2)*rng.standard_normal((4,n,1))
    offsets=[x.static*SD[:,None,None]*g for g in (common,other)]
    dist=x.static*DIST[:,None,None]*rng.standard_normal((4,n,1))
    phase=x.static*PHASE[:,None,None]*rng.standard_normal((4,n,1))
    walk=draw_walk(x,rng,n,chol,mid).reshape(4,len(mid),n,K)
    a=np.empty((n,2))
    b1,b0=np.empty_like(a),np.empty_like(a)
    bad=np.zeros(n,bool)
    for i,(fg,v,fd,j,w,dp,dm,vj) in enumerate(equipment()):
        def variances(ix,cal):
            # Block-mean settings first, then square the three amplitudes.
            dv,dj,dw,df=walk[:,ix]+offsets[i//2] if cal else walk[:,ix]
            h=rows[ix]["windows"]*ph.T/DAY
            var=x.q**2*h/6 if x.moment else 0.
            j2=(1+dj)**2+var+(x.slope*h)**2/12*x.moment
            P=fg*(1+df)+(v+vj*(j2-1))*((1+dv)**2+var)
            M=fd*(1+df)+j*j2+w*((1+dw)**2+var)
            if cal:
                P+=dp*dist[i]
                M+=dm*dist[i]
            else:
                dc=2*ph.T*x.dc*(1 if i<2 else (pp.B/pp.A)**2)
                P+=dc
                M-=dc
            bad[:]|=((P<=0)|(M<=0)|(df<=-1)|(dj<=-1)|(dw<=-1)|(dv<=-1)).any(axis=1)
            return P,M
        lp,lm=0.,0.
        for ix in ids[i]:
            p,m=variances(ix,True)
            df=rows[ix]["windows"]-1
            lp=lp+cal_log(p,df,1/len(ids[i]),rng)
            lm=lm+cal_log(m,df,1/len(ids[i]),rng)
        p,m=variances(main[i],False)
        low=np.exp(-m)*np.cos(phase[i])
        high=np.exp(-p)
        p,m=np.exp(lp),np.exp(lm)
        l1,h1,l0,h0=intrinsic(x.sigma)[i]
        def obs(l,h):
            return readout(low*l,high*h,p,m,ny[i],nx[i],rng)
        if i<2:
            a[:,i]=obs(l1,h1)
        else:
            b1[:,i-2]=obs(l1,h1)
            b0[:,i-2]=obs(l0,h0)
    hat=est.invert_scores(a,pp.A,pp.DA)
    f=mapping()(hat)
    return hat,pp.contrast(f,b0),pp.contrast(f,b1),bad

def limits(k,n,alpha):
    return (float(beta.ppf(alpha,k,n-k+1)) if k else 0.,
            float(beta.isf(alpha,k+1,n-k)) if k<n else 1.)

def simulate(x,n,seed,family=1,raw=False):
    if not (-1<=x.rho<=1 and 0<=x.carry<=1 and x.overhead>=0 and x.q>=0):
        raise ValueError(x)
    layout=timing(x)
    rng=np.random.default_rng(seed)
    chunk=max(1,16384//x.cycles)
    hat,c0,c1,bad=map(np.concatenate,zip(*(sample(x,rng,min(n-i,chunk),layout) for i in range(0,n,chunk))))
    if raw:
        return hat,c0,c1,bad
    valid=(~bad)&np.isfinite(hat+c0+c1)
    # Invalid campaigns count against every criterion, including false positives.
    fp=(c0>x.threshold)|~valid
    move=(c1>x.threshold)&valid
    ok=(np.abs(hat-x.sigma)<=.01*x.sigma)&valid
    out=dict(**asdict(x),threshold=x.threshold,**layout[0],reps=n,seed=seed,family=family,
             invalid=int((~valid).sum()),nonphysical=int(bad.sum()))
    for name,event in [("fp",fp),("power",move),("accuracy",ok),("both",move&ok)]:
        k=int(event.sum())
        out[name+"_count"]=k
        out[name]=k/n
        if name!="both":
            out[name+"_bound"]=limits(k,n,.05/(3*family))[int(name=="fp")]
    d=hat[valid]-x.sigma
    if d.size==0:
        raise ValueError("No valid campaigns in this scenario. Check the hardware model.")
    out.update(bias_um=d.mean(),sd_um=d.std(),p025_um=np.quantile(d,.025),p975_um=np.quantile(d,.975),
               p95_abs_um=np.quantile(abs(d),.95),h0_q95=np.quantile(c0[valid],.95),
               h1_q10=np.quantile(c1[valid],.10))
    out["passed"]=bool(out["fp_bound"]<=.05 and out["power_bound"]>=.90 and out["accuracy_bound"]>=.95)
    return out
