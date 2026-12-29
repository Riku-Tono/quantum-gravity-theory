"""Independent trial simulations. Read the fixed plans and generate raw YY counts."""
import json
import numpy as np
from scipy.stats import binom,beta
from scipy.optimize import brentq
from spatial import OUT, VIB5, environment, rates, yy, vibration
from design import PLANS, save, write, symmetric, operating, BAND, points

REPS=100_000
GUARD=-.04
SIZES={'base':4_000_000,'short':3_000_000,'fast':3_000_000,'tail':6_000_000}


def draws(rng,n,w,y,size):
    """Random counts in each distance, conditional binomial parity counts."""
    allocated=rng.multinomial(n,abs(w),size)
    k=rng.binomial(allocated,(1+y)/2)
    positive=np.where(w>0,k,allocated-k).sum(axis=1)
    if len(w)>2:
        gate=(2*k[:,1] < (1+GUARD)*allocated[:,1])
    else:
        gate=np.ones(size,bool)
    return positive,gate


def validate(design):
    rows=[]
    for i,(key,spec) in enumerate(design['plans'].items()):
        L,t,d,ints=PLANS[key]
        w=np.array(spec['weights'])
        assert d==spec['D'] and L==spec['L'] and t==spec['T']
        np.testing.assert_array_equal(w,np.array(ints)/1000)
        n=SIZES[key]
        k=symmetric(n)
        for h,j in enumerate([0,3]):
            m=spec['models'][h]
            rng=np.random.default_rng([design['seed'],i,h])
            y=points(key,j,spec['vib10'],n=16)
            edge=points(key,j,spec['vib10'],m['min_width'],m['min_strength'],m['min_dc'],16)
            for label,mean in [('nominal',y),('worst_grid',edge),
                               ('adverse_readout',edge-(1-2*h)*np.sign(w)*.0005)]:
                z,ok=draws(rng,n,w,mean,REPS)
                if j: z=n-z
                margin=(1-2*h)*(mean@w)
                good,bad=operating(n,margin)
                right=int(np.sum(ok & (z>=k)))
                wrong=int(np.sum(ok & (z<=n-k)))
                if abs(np.mean(z>=k)-good) > 6*np.sqrt(good*(1-good)/REPS)+5/REPS:
                    raise ArithmeticError('MC/binomial discrepancy')
                rows.append(dict(plan=key,truth=m['model'],case=label,N=n,reps=REPS,cut=k,
                      score=mean@w,correct=right,wrong=wrong,undecided=REPS-right-wrong,
                      gate_failed=int((~ok).sum()),signed_exact_correct=good,signed_exact_wrong=bad))
    for r in rows:
        # One family for both performance limits on all 24 fixed rows.
        p=.05/(2*len(rows))
        a,b=r['correct'],r['wrong']
        r['simultaneous_correct_lower']=beta.ppf(p,a,REPS+1-a) if a else 0.
        r['simultaneous_wrong_upper']=beta.isf(p,b+1,REPS-b) if b<REPS else 1.
    save('confirmation.csv',rows)


def fixed():
    # Prespecified single-point rule, H0=G3, H1=DP.
    d,L,t=57.5,5.5,5.
    g,b=environment(d,L)
    a,u=rates(d,L)
    c,v=rates(d,L,components=3)
    p0=(1+yy(c,v,g,b,t))/2
    p1=(1+yy(a,u,g,b,t))/2
    assert p1>p0
    rows=[]
    for n in [50_000,100_000,125_000,150_000,200_000,250_000,500_000]:
        k=int(binom.isf(.05,n,p0))+1
        for dc in [0.,-.00075,.00075,-.00018,.00018]:
            y0,y1=yy(c,v,g,b,t,dc=dc),yy(a,u,g,b,t,dc=dc)
            rows.append(dict(N=n,days=n*t/86400,D=d,dc=dc,YY_G3=y0,YY_DP=y1,cut=k,
                    FPR=binom.sf(k-1,n,(1+y0)/2),power=binom.sf(k-1,n,(1+y1)/2)))
    save('fixed.csv',rows)


def robustness(design):
    stress=[]
    for name,spec in design['plans'].items():
        if name=='tail': continue
        L,t,d,wt=PLANS[name]
        d=np.array(d,dtype=float)
        w=np.array(wt)/1000
        g,b=environment(d,L,t,spec['vib10'])
        n=SIZES[name]
        lower=spec['worst']
        margin95=brentq(lambda x: operating(n,x)[0]-.95,0,.01)
        spec_limit=lower-margin95
        vib3=vibration(t,3.)
        g3,b3=environment(d,L,t,vib3)
        for j in [0,3]:
            sign=1 if j==0 else -1
            a,u=rates(d,L,t,components=j)
            y=yy(a,u,g,b,t)
            def moved(dd):
                dist=d+dd
                return yy(*rates(dist,L,t,components=j),*environment(dist,L,t,spec['vib10']),t)
            def assess(case,v):
                s=v@w
                good,bad=operating(n,sign*s)
                # A missing guard pass can only decrease assignment probabilities.
                err=max(0,-GUARD+v[1])
                stress.append(dict(plan=name,truth='DP' if j==0 else 'G3',case=case,N=n,
                  S=s,YY2=v[1],shape_correct=good,shape_wrong=bad,
                  extra_score_95=spec_limit,guard_mean_pass=bool(err==0)))
            assess('nominal',y)
            for k in [0.00005,.0001,.00018,.0003,.0005,.00075]:
                # Choose the sign per location adversarially. Monotone in dc.
                assess('differential_c_'+str(k),yy(a,u,g,b,t,dc=-sign*np.sign(w)*k))
            for eps in [.0005,.001,.002,.003,.004]:
                assess('differential_readout_'+str(eps),y-sign*np.sign(w)*eps)
            for err in [.01,.05,.1,.25,.5]:
                left,right=moved(-err),moved(err)
                assess('distance_endpoints_'+str(err),np.where(sign*w*(left-right)<0,left,right))
            for phase in [.025,.05,.10,.20]:
                assess('differential_phase_'+str(phase),yy(a,u,g,b,t,phase=np.where(sign*w>0,phase,0)))
            for gain in [.9,.8,.7,.5]:
                assess('visibility_'+str(gain),gain*y)
            for components in [4,5,8]:
                assess('replace_signal_GL'+str(components),yy(*rates(d,L,t,components=components),g,b,t))
            assess('vibration_slope3',yy(a,u,g3,b3,t))
            assess('no_correlated_floor',yy(a,u,g,b-.005*(L/10)**2*(1-.064/(2*t))*2**(-(d-10)/10),t))
            assess('no_signal',yy(0,0,g,b,t))
    save('stress.csv',stress)


def drift(design):
    """100 cycles. Common linear drift and independent static differential offsets.
    A fresh random multinomial allocation in each cycle, binned by distance.
    """
    plan='base'
    spec=design['plans'][plan]
    L,t,d,wt=PLANS[plan]
    w=np.array(wt)/1000
    n=SIZES[plan]
    cycles=100
    reps=12000
    k=symmetric(n)
    g,b=environment(d,L)
    rows=[]
    for i,j in enumerate([0,3]):
        a,u=rates(d,L,components=j)
        for h,sd in enumerate([0.,.0001,.0003,.0006,.001]):
            rng=np.random.default_rng([design['seed'],500,i,h])
            # Drifts share a time axis, with starting and ending values in the box.
            start,stop=rng.uniform(-BAND,BAND,(2,reps,1))
            # Truncated at four standard deviations by clipping, fixed per run.
            bias=sd*np.clip(rng.normal(size=(reps,4)),-4,4)
            pos=np.zeros(reps,dtype=int)
            check=np.zeros((reps,2),dtype=int)
            for x in (np.arange(cycles)+.5)/cycles:
                dc=(1-x)*start+x*stop+bias
                y=yy(a,u,g,b,t,dc=dc)
                count=rng.multinomial(n//cycles,abs(w),reps)
                plus=rng.binomial(count,(1+y)/2)
                pos+=np.where(w>0,plus,count-plus).sum(axis=1)
                check+=np.c_[count[:,1],plus[:,1]]
            passed=2*check[:,1] < (1+GUARD)*check[:,0]
            if i: pos=n-pos
            good=int(np.sum(passed & (pos>=k)))
            bad=int(np.sum(passed & (pos<=n-k)))
            rows.append(dict(plan=plan,model='DP' if not i else 'G3',cycles=cycles,
                        sd=sd,N=n,reps=reps,correct=good,wrong=bad,undecided=reps-good-bad))
    save('drift.csv',rows)


if __name__=='__main__':
    design=json.loads((OUT/'design.json').read_text())
    validate(design)
    fixed()
    robustness(design)
    drift(design)
    print('Finished independent checks')
