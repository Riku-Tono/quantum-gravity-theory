"""Uniform-sphere DP and longitudinal exchange. Length inputs in micrometres."""
from math import pi, sqrt
import numpy as np
from scipy.constants import G, hbar, c
from scipy.optimize import brentq
from scipy.special import spherical_jn, roots_legendre, erf

MASS = 1e-14
R = (3*MASS/(4*pi*3500))**(1/3)*1e6
K = G*MASS**2/hbar*1e6  # micrometres per s
T, N, TAU = 5.,64,.001
FRACTION = N*TAU/T
JITTER, EPS, WHITE = 1e-8, 1e-7, 0.10  # s, relative, pm/sqrt(Hz)
VIB10 = .0030108755599647674  # path_exchange/results/candidates.csv row A
C7 = 23*c*(R*1e-6)**6*((5.7-1)/(5.7+2))**2/(4*pi)*1e42  # um^7/s
Q,W = roots_legendre(80)
Q,W = 4.5*(1+Q),9/pi*W*np.exp(-(4.5*(1+Q))**2)  # q=k*sigma on [0,9]
TH,WT = roots_legendre(32)
COS = np.cos((TH+1)*pi/4)
WT = WT/2


def kernel(r,sigma=10.,radius=R):
    """Two independent uniform balls, Gaussian regularisation on each."""
    r,s = np.asarray(r,float),np.asarray(sigma,float)
    if np.any(s<=0) or radius<0:
        raise ValueError("invalid size")
    k = Q/s[...,None]
    if radius==0:
        form = 1
    else:
        x=k*radius
        form = 3*spherical_jn(1,x)/x
    return (np.sinc(r[...,None]*k/pi)*form**2*W).sum(axis=-1)/s


def quadrature(L,fraction=FRACTION):
    return L*np.r_[1.,COS],np.r_[1.-fraction,WT*fraction]


def rates(D,L,sigma=10.,radius=R,fraction=FRACTION,transverse=False):
    """Return single-particle a and signed cross rate u, averaged over the exchange."""
    D,s = np.asarray(D,float),np.asarray(sigma,float)
    if np.any(D <= (0 if transverse else L)+2*radius):
        raise ValueError("require nonintersecting balls")
    ell,w = quadrature(L,fraction)
    f = lambda r: kernel(r,s[...,None],radius)
    a=K*((f(0)-f(ell))@w)
    distances = D[...,None]
    cross = (f(np.hypot(distances,ell)) if transverse else
             (f(distances-ell)+f(distances+ell))/2)
    u=K*((f(distances)-cross)@w)
    return np.broadcast_to(a,np.shape(u)),u


def node(L,sigma=10.,radius=R,fraction=FRACTION):
    lo=L+2*radius+1e-7
    hi=4*sigma+lo
    fn=lambda d:rates(d,L,sigma,radius,fraction)[1]
    if fn(lo)<=0 or fn(hi)>=0:
        raise ValueError("No bracket for a physical zero")
    return brentq(fn,lo,hi)


def invert_node(D,L,radius=R,fraction=FRACTION):
    return brentq(lambda s:rates(D,L,s,radius,fraction)[1],5,16)


def realspace_kernel(r,sigma=10.,radius=R):
    """Independent calculation via separation density of two points in a ball."""
    q,w=roots_legendre(22)
    x=1+q
    pdf=3*x**2*(1-3*x/4+x**3/16)
    rr=np.asarray(r)[...,None,None]
    z=radius*x[:,None]
    dist=np.sqrt(rr**2+z**2-2*rr*z*q)
    return ((erf(dist/(2*sigma))/dist)@(w/2))@(pdf*w)


def realspace_u(d,L):
    z,w=roots_legendre(26)
    ell=L*np.cos(pi*(z+1)/2)
    f=realspace_kernel
    v=lambda b:f(d)-.5*(f(d+b)+f(d-b))
    return K*((1-FRACTION)*v(L)+FRACTION*(v(ell)@w/2))


def environment(D,L,white=WHITE,jitter=JITTER,epsilon=EPS):
    """Effective Gaussian dephasing. Static differential phase separately compensated.
    P,M denote Var(phiA +/- phiB)/2. Impose independence of effective contributions.
    """
    D=np.asarray(D,float)
    if np.any(D<=L+2*R):
        raise ValueError("overlapping balls")
    ell,w=quadrature(L)
    near,far = D[...,None]-ell,D[...,None]+ell
    H=C7*(near**-7-far**-7)
    kappa=7*C7*(near**-8-far**-8)
    derivative=7*C7*(near**-8+far**-8)
    bias=epsilon*L*T/2*(derivative@w)
    j=4*N*jitter**2*H[...,0]**2/(8*T)
    pos=(white*1e-6)**2*((kappa*kappa)@w)/16
    # Auxiliary reconstruction leaves static centre uncertainty 1 nm and drift 1 nm/s.
    # Ideal even schedule cancels their first-order terms. Small mismatch neglected.
    scl=(L/10)**2
    vib=np.broadcast_to(VIB10*scl,D.shape)
    damp=scl*(1-FRACTION/2)
    g=.020*damp+vib+j+pos
    b=.005*damp*2**(-(D-10)/10)+vib-j-pos
    return dict(g=g,b=b,P=2*T*(g+b),M=2*T*(g-b),vib=vib,
                cp_jitter=j,cp_position=pos,bias=bias,kappa_per_pm=kappa[...,0]*1e-6)


def moments(D,L,sigma=10.,**kw):
    a,u=rates(D,L,sigma)
    out=environment(D,L,**kw)
    P,M=out["P"],out["M"]
    p,m=P+2*T*(a+u),M+2*T*(a-u)
    y,x=(np.exp(-m)-np.exp(-p))/2,(np.exp(-m)+np.exp(-p))/2
    naive=(np.exp(-m)*np.cos(out["bias"])-np.exp(-p))/2
    corrected=np.exp(-2*T*a)*np.sinh(2*T*u)
    margin=np.sinh(p/2)*np.sinh(np.minimum(m/2,700))
    return dict(**out,a=a,u=u,v=u+out["b"],YY=y,XX=x,YY_unphased=naive,
                corrected=corrected,sep_margin=margin)


def score(yy,xx,P_hat,M_hat):
    """Expectation of a +/-1 random-basis trial, and factor undoing its normalization."""
    top=np.maximum(P_hat,M_hat)
    wy=(np.exp(M_hat-top)+np.exp(P_hat-top))/2
    return wy*yy+np.sign(M_hat-P_hat)*(1-wy)*xx,top
