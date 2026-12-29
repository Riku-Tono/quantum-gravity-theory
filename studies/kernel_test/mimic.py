"""Stress test of all three designs. Refit to exact DP predictions before sampling.
The seven-observable fit is a numerical example, not the global separation bound.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre
from scipy.stats import beta

import spatial as sp
import refit
from design import write, save

D = np.array([18.,27.,48.,61.,99.,127.])
P = np.array([5,6,15,8,18,16,32]) / 100
N, REPS, SEED = 32_000_000, 100_000, 3012202612
ALPHA, SEP = .05, .00110
z,v=roots_legendre(3)
BASE=np.r_[20/(1+z[::-1]),sp.K*v[::-1]/(20*np.sqrt(np.pi))]


def mix(sizes,d,L=5.5,t=5.,n=16):
    w,c=sizes.reshape(2,3)
    return sum(a*s*np.sqrt(np.pi)/(2*sp.K)*np.r_[*sp.rates(d,L,t,s/2,1,n)]
               for s,a in zip(w,c))


def all_means(au,d,L,t,vib,dc=0.):
    a,u=au[0],au[1:]
    g,b=sp.environment(d,L,t,vib,16)
    y=sp.yy(a,u,g,b,t,dc=dc)
    x=np.exp(-2*t*(a+g))*np.cosh(2*t*(u+b+dc))
    return np.r_[x,y]


def mimic(d,L,t,vib,free):
    dp=np.r_[*sp.rates(d,L,t,n=16)]
    def expand(x):
        p=BASE.copy()
        p[free]*=np.exp(x)
        return p
    fit=least_squares(lambda x:1e5*(mix(expand(x),d,L,t,n=8)-dp),np.zeros(len(free)),
                      bounds=(-1.,1.),gtol=1e-9)
    pars=expand(fit.x)
    alt=mix(pars,d,L,t)
    f=lambda r:all_means(r,d,L,t,vib)
    diff=abs(f(alt)-f(dp))
    if not fit.success or diff.max()>1e-10:
        raise ArithmeticError(diff)
    return dict(D=d,L=L,T=t,widths=pars[:3],amplitudes=pars[3:],relative=pars/BASE,
                max_abs_rate_delta=max(abs(alt-dp)),max_abs_XX_YY_delta=max(diff),
                DP_XX_YY=f(dp),G3_XX_YY=f(alt))


def measure(au,d=D,dc=0.):
    return all_means(au,d,5.5,5.,sp.VIB5,dc)[len(D)-1:]


def attack():
    target,model=refit.response(D)
    centre=measure(target)
    rng=np.random.default_rng(SEED)
    def values(x):
        au,der=model(x)
        mu=measure(au)
        x0=np.exp(-10*(au[0]+sp.environment(D,5.5)[0]))*np.cosh(10*(au[1:]+sp.environment(D,5.5)[1]))
        jac=np.vstack([mu[-1]*der[-1]-mu[0]*der[0],
                       x0[:,None]*der[1:]-mu[1:,None]*der[0]])
        return 1e4*np.sqrt(P)*(mu-centre),1e5*np.sqrt(P)[:,None]*jac
    bounds=np.log([[6]*3+[.00001]*3,[160]*3+[20]*3])
    starts=[np.log(BASE),refit.seed(),np.log([11.5,19,42,1.,1.2,.84])]
    starts.extend(np.log(np.r_[np.sort(np.exp(rng.uniform(np.log(7),np.log(120),3))),
                                rng.uniform(.4,2,3)]) for _ in range(21))
    trials=[least_squares(lambda x:values(x)[0],start,jac=lambda x:values(x)[1],
                          x_scale='jac',bounds=bounds,max_nfev=1500) for start in starts]
    fit=min((r for r in trials if r.success),key=lambda r:r.cost)
    order=np.argsort(fit.x[:3])
    pars=np.exp(np.r_[fit.x[:3][order],fit.x[3:][order]])
    ref=np.r_[*sp.rates(D,5.5,n=16)]
    alt=mix(pars,D)
    np.testing.assert_allclose(target,ref,rtol=0,atol=1e-11)
    np.testing.assert_allclose(model(fit.x)[0],alt,rtol=0,atol=1e-11)
    mu=measure(alt)
    rms=np.linalg.norm((mu-centre)*np.sqrt(P))
    if rms<=SEP:
        raise ArithmeticError("counterexample to proposed separation")
    return dict(D=D,weights=P,starts=len(trials),converged=sum(int(x.success) for x in trials),
                widths=pars[:3],amplitudes=pars[3:],rms=rms,DP=centre,G3=mu),alt


def simulate(attack_result, alt):
    rng=np.random.default_rng(SEED+1)
    centre=attack_result['DP']
    n=np.rint(P*N).astype(int)
    cut=SEP-np.sqrt(2*np.log(1/ALPHA)/N)
    rows=[]
    def check(name,mu):
        k=rng.binomial(n,(1+mu)/2,size=(REPS,len(n)))
        residual=2*k/n-1-centre
        stat=np.sqrt((residual**2)@P)
        count=int((stat<cut).sum())
        rows.append(dict(case=name,N=N,reps=REPS,mean_distance=np.linalg.norm((mu-centre)*np.sqrt(P)),
                         threshold=cut,reject_G3=count,undecided=REPS-count))
    dp=np.r_[*sp.rates(D,5.5,n=16)]
    for name,au in [('DP',dp),('G3_original',mix(BASE,D)),('G3_refitted',alt)]:
        check(name,measure(au))
        if name=='G3_original':
            continue
        for dc in [.00005,.0001,.00018,.0003,.00075]:
            for sign in [-1,1]:
                check(name+'_dc_'+str(sign*dc),measure(au,dc=sign*dc))
        for eps in [.0005,.001,.002,.005,.01]:
            check(name+'_loss_'+str(eps),measure(au)*(1-eps))
    for ds in [-.1,-.01,-.001,.001,.01,.1]:
        check("DP_sigma_"+str(10+ds),measure(np.r_[*sp.rates(D,5.5,width=10+ds,n=16)]))
    for offset in [-.1,-.01,.01,.1]:
        check("DP_distance_"+str(offset),measure(np.r_[*sp.rates(D+offset,5.5,n=16)],D+offset))
    for j in [4,5,8,12]:
        check('GL'+str(j),measure(np.r_[*sp.rates(D,5.5,components=j,n=16)]))
    p=.05/(2*len(rows))
    for row in rows:
        h=row['reject_G3']
        row['lower']=beta.ppf(p,h,REPS+1-h) if h else 0.
        row['upper']=beta.isf(p,h+1,REPS-h) if h<REPS else 1.
    save("refitted_mc.csv",rows)


def main():
    a=mimic(np.array([22.,36.,59.,97.]),5.5,5.,sp.VIB5,[0,1,3,4,5])
    b=mimic(np.array([22.,62.,102.]),7.75,2.5,.00025975850946164866,[0,1,3,4])
    six,alt=attack()
    simulate(six,alt)
    write("mimic.json",dict(seed=SEED,reference=BASE,base=a,independent=b,six=six))
    print("Maximum errors at four and three distances:",a['max_abs_XX_YY_delta'],b['max_abs_XX_YY_delta'])
    print("Six-distance numerical fit RMS:",six['rms'])


if __name__=='__main__':
    main()
