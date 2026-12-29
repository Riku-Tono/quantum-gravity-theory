"""Forward-only predictions and independent count simulation for a fixed geometry."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import chi2

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'sigma_zero'
sys.path.insert(0,str(SRC))
from physics import T, R, rates, moments, node, score
from estimate import invert_scores, joint_sign_rejection

OUT=HERE/'results'
A,B=5.5,7.75
DA,DB=(18.5,21.),(18.75,21.)
NOMINAL=10.
NULL_GRID=(9.9,10.,10.1)
ALPHA=.05
# N_A and N_B count main shots across both settings. Each m is per distance.
LEGACY=(450000,5000,1200000,20000)
PRIMARY=(2000000,40000,4000000,80000)
PLANS=[
 (450000,5000,n,20000) for n in (100000,300000,500000,600000,700000,800000,1000000,1200000,4000000)
] + [(1500000,30000,2500000,60000),(2000000,40000,3000000,80000),
     (2000000,40000,3500000,80000),PRIMARY,(2500000,50000,4500000,100000)]
REPS=100000
NULL_N=59999
BASE_SEED=29122026


def rng(*code):
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED,*code]))


def true_channels(L,sigma=10.,stationary=False,dc=0.,phase=0.):
    """Generator only. For H0 translate the intrinsic curve, never the environment."""
    ds=np.array(DA if L==A else DB)
    ref=moments(ds,L,sigma)
    offset=node(B,sigma)-node(A,sigma) if stationary and L==B else 0.
    a,u=rates(ds+offset,L,sigma)
    P,M=ref['P'],ref['M']
    if np.any(P+2*T*dc<0) or np.any(M-2*T*dc<0):
        raise ValueError("invalid dephasing covariance")
    low=np.exp(-M-2*T*(a-u-dc))*np.cos(phase)
    high=np.exp(-P-2*T*(a+u+dc))
    return P,M,(low-high)/2,(low+high)/2


def observe(channels,N,m,size,random):
    """Sample Gaussian reference variances and independent randomized-basis shots."""
    if N%2 or N<2 or m<2:
        raise ValueError("invalid allocation")
    P,M,y,x=channels
    ph,mh=random.chisquare(m-1,(2,size,2))/(m-1)*np.stack([P,M])[:,None,:]
    mu,h=score(y,x,ph,mh)
    n=N//2
    k=random.binomial(n,(1+mu)/2)
    return dict(z=np.exp(h)*(2*k/n-1),k=k,ph=ph,mh=mh)


def forecast(sigma):
    """No validation observations accepted. Each output is a function of A alone."""
    s=np.asarray(sigma)
    if s.ndim==0:
        da,db=node(A,s),node(B,s)
    else:
        da=np.array([node(A,v) for v in s])
        db=np.array([node(B,v) for v in s])
        s=s[...,None]
    angles=[]
    for delta in (np.asarray(0.),np.asarray(db-da)[...,None]):
        a,u=rates(np.array(DB)+delta,B,s)
        z=np.exp(-2*T*a)*np.sinh(2*T*u)
        angles.append(z)
    return np.concatenate([np.stack([da,db],axis=-1),*angles],axis=-1)


def make_map():
    # More than the training inverse table's full physical branch.
    ss=np.linspace(9.4,10.8,71)
    return CubicSpline(ss,forecast(ss),axis=0,extrapolate=False)


def weights(z):
    return z[...,0]/(z[...,0]-z[...,1])


def train(data,spline=None):
    sigma=invert_scores(data['z'],A,DA)
    if spline is None:
        if len(sigma)!=1 or not np.isfinite(sigma[0]):
            raise ValueError("The training data do not bracket a zero")
        f=forecast(sigma[0])[None,:]
    else:
        f=spline(sigma)
    return sigma,f


def contrast(f,z):
    # Under a positive-gain translated (stationary-root) template the mean is zero.
    w0=weights(f[...,4:6])
    return (1-w0)*z[...,0]+w0*z[...,1]


def secant(f,z):
    """One diagnostic readout of distance. It never feeds back into a forecast."""
    ok=(z[...,0]>0)&(z[...,1]<0)
    r=z[...,0]/np.where(ok,z[...,0]-z[...,1],1.)
    bias=DB[0]+(DB[1]-DB[0])*weights(f[...,2:4])-f[...,1]
    return np.where(ok,DB[0]+(DB[1]-DB[0])*r-bias,np.nan)


def channel_variance(L,N,m):
    P,M,y,x=true_channels(L)
    # Randomized basis and two independent chi-square reference variances.
    z=((x+y)*np.exp(M)-(x-y)*np.exp(P))/2
    shot=2*(np.exp(2*np.maximum(P,M))-z*z)/N
    cal=((M*(x+y)*np.exp(M))**2+(P*(x-y)*np.exp(P))**2)/(2*(m-1))
    return shot+cal


def predictive_cov(plan):
    """Local delta covariance around the declared nominal design, including A error."""
    na,ma,nb,mb=plan
    d=.0001
    def z(l,s):
        return moments(DA if l==A else DB,l,s)['corrected']
    g=(z(B,10+d)-z(B,10-d))/(2*d)
    a=z(A,10)
    dr=np.array([-a[1],a[0]])/(a[0]-a[1])**2
    rs=(weights(z(A,10+d))-weights(z(A,10-d)))/(2*d)
    var_s=np.sum(dr**2*channel_variance(A,na,ma))/rs**2
    return np.diag(channel_variance(B,nb,mb))+np.outer(g,g)*var_s


def discrepancy(f,z,cov):
    delta=z-f[...,2:4]
    return np.einsum('...i,ij,...j->...',delta,np.linalg.inv(cov),delta)


def jsonable(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def write_json(path,value):
    path.write_text(json.dumps(value,default=jsonable,indent=2,ensure_ascii=False,
                               allow_nan=False)+'\n',encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
