"""Distance contrast robust to six independent component changes.
Widths and distances in micrometres, rates in s^-1. Run in a separate interpreter.
"""
import json
from itertools import product

import numpy as np
from scipy.optimize import linprog, differential_evolution
from scipy.special import roots_legendre
from scipy.stats import binom, beta, qmc

from spatial import K, OUT, environment, rates, yy, vibration
from design import save, write

L, T = 7.75, 2.5
VIB = .00025975850946164866
D = np.array([22., 62., 102.])
W = np.array([.084, .416, -.500])
CUT, GATE, N, SEED = -.01464, -.01, 6_000_000, 3012202611
DC = .00075 * (L/5.5)**2
z, v = roots_legendre(3)
WIDTH = 20/(1+z[::-1])
AMP = K*v[::-1]/(20*np.sqrt(np.pi))
G, B = environment(D,L,T,VIB,16)


def component(i, mult, d=D, n=8):
    """[a,u(D)] for one component at the reference amplitude, or DP for i=3."""
    if i==3:
        a,u = rates(d,L,T,10*mult,0,n)
        return np.r_[a,u]
    s = WIDTH[i]*mult
    # One Legendre point at half-width s/2 gives the desired exponent,
    # with amplitude 2K/(s sqrt(pi)). Replace that amplitude by AMP[i].
    a,u = rates(d,L,T,s/2,1,n)
    return np.r_[a,u]*(AMP[i]*s*np.sqrt(np.pi)/(2*K))


def means(j, x, n=16):
    ids = [3] if j==1 else [0,1,2]
    p = sum(component(i,x[k],n=n)*x[len(ids)+k] for k,i in enumerate(ids))
    return yy(p[0],p[1:],G,B,T,dc=DC*x[-1])


def pilot():
    """Separate the two training grids by a signed, zero-sum contrast plus an offset."""
    d=np.arange(22.,231.,2)
    g,b=environment(d,L,T,VIB)
    mat=[]
    for j in [1,-1]:
        if j==1:
            au=np.array([component(3,s,d)*a for s in np.linspace(.95,1.05,5) for a in [.9,1,1.1]])
        else:
            comp=[[component(i,m,d) for m in [.9,1,1.1]] for i in range(3)]
            au=np.array([sum(a[k]*row[k] for k in range(3))
                         for row in product(*comp) for a in product([.9,1.1],repeat=3)])
        for h in [-1,1]:
            y=yy(au[:,:1],au[:,1:],g,b,T,dc=h*DC)
            mat.extend(j*np.c_[y,-y,np.ones(len(y))])
    k=len(d)
    eq=np.array([np.r_[np.ones(k),-np.ones(k),0,0],np.r_[np.ones(2*k),0,0]])
    fit=linprog(np.r_[np.zeros(2*k+1),-1],np.c_[-np.array(mat),np.ones(len(mat))],
                np.zeros(len(mat)),eq,[0,1],bounds=[(0,1)]*(2*k)+[(-1,1),(0,1)],method='highs')
    if not fit.success:
        raise ArithmeticError(fit.message)
    w=fit.x[:k]-fit.x[k:2*k]
    selected=abs(w)>1e-6
    return dict(training_rows=len(mat),D=d[selected],w=w[selected],cut=-fit.x[-2],margin=fit.x[-1])


def grid(j, steps=512):
    """Piecewise linear tables of 2T*[a,u]. Each component has its own width grid."""
    ids=[3] if j==1 else [0,1,2]
    lo=.95 if j==1 else .9
    nodes=np.linspace(lo,2-lo,steps+1)
    tables=[]
    err=0.
    for i in ids:
        table=2*T*np.array([component(i,m) for m in nodes])
        tables.append(table)
        # Bound the second derivative in the width multiplier. The difference
        # has total absolute coefficient 2, both spatial averages have mass 1.
        curvature=(2*K*(2+2/np.e)/(10*np.sqrt(np.pi)*lo**3)
                   if i==3 else 10*AMP[i]/lo**2)
        err+=2*T*1.1*curvature*((2-2*lo)/steps)**2/8
    return nodes,tables,err


def enclose(j, tables, err, target=.00170, guard=.015):
    """Subdivide until the score margin AND the upper bound on YY(62) pass.
    Check j*(S-CUT)>=target as a sign after multiplying by exp(2Ta)>0.
    This is ordinary floating-point, not an interval arithmetic certificate.
    """
    k=len(tables)
    # Variables [2Ta, 2Tu_1, ..., 2Tu_3]. Include the signed common residual.
    tables=tables+[np.array([[0.,-1.,-1.,-1.],[0.,1.,1.,1.]])*2*T*DC]
    start=np.array([[0,len(t)-1,.9,1.1] for t in tables],float)
    start[-1,2:]=[1.,1.]
    todo=[(start,0)]
    leaves=depth=0
    lowest=np.full(2,np.inf)
    # Row 0: j*(S-CUT) - target. Row 1: -YY_2 - guard.
    weights=np.vstack([j*W,[0.,-1.,0.]])*np.exp(-2*T*G)
    baseline=np.array([-j*CUT-target,-guard])
    while todo:
        box,level=todo.pop()
        intervals=[t[int(l):int(r)+1] for (l,r,_,_),t in zip(box,tables)]
        lo=np.array([z.min(0) for z in intervals])
        hi=np.array([z.max(0) for z in intervals])
        amp=box[:,2:]
        a=np.minimum(lo*amp[:,0:1],lo*amp[:,1:])
        b=np.maximum(hi*amp[:,0:1],hi*amp[:,1:])
        low=a.sum(0)-err
        high=b.sum(0)+err
        x=(low+high)/2
        radius=(high-low)/2
        r=x[1:]+2*T*B
        # Tangent lower bound for positive exp coefficient, negative exp
        # uses Taylor error. Bound both signs of sinh curvature on each box.
        val=baseline*np.exp(x[0])+weights@np.sinh(r)
        grad=np.column_stack((baseline*np.exp(x[0]),weights*np.cosh(r)))
        rem=np.maximum(-baseline,0)*np.exp(high[0])*radius[0]**2/2
        rem+=abs(weights)@(np.sinh(abs(r)+radius[1:])*radius[1:]**2/2)
        bound=val-grad@x-rem-abs(grad).sum(axis=1)*err
        for z,(l,h) in zip(intervals,amp):
            # A linear functional on each interpolated segment attains its
            # minimum at a knot. Amplitudes are positive and independent.
            m=(z@grad.T).min(axis=0)
            bound+=np.minimum(l*m,h*m)
        if np.all(bound>=0):
            leaves+=1
            lowest=np.minimum(lowest,bound)
            depth=max(depth,level)
            continue
        if level>60 or leaves>500000:
            raise ArithmeticError((j,level,leaves,box,bound))
        # Split the variable with the largest influence on the Taylor error.
        importance=np.array([.14,.10,.20,.10])
        width=((hi-lo)*amp[:,1:])@importance
        width[box[:,1]-box[:,0]<2]=0.
        strength=(np.maximum(abs(lo),abs(hi))*(amp[:,1:]-amp[:,:1]))@importance
        idx,col=divmod(int(np.argmax(np.column_stack([width,strength]))),2)
        col*=2
        mid=box[idx,col:col+2].mean()
        if col==0:
            mid=int(mid)
        left,right=box.copy(),box.copy()
        left[idx,col+1]=right[idx,col]=mid
        todo.extend([(left,level+1),(right,level+1)])
    return dict(margin=target,YY62_upper=-guard,boxes=leaves,depth=depth,
                interpolation_bound=err,min_transformed_slack=lowest)

def extremes(j, nodes, tables):
    """Quasi-random scan and a separate local/global heuristic search for stress cases."""
    k=len(tables)
    bounds=[(nodes[0],nodes[-1])]*k+[(.9,1.1)]*k+[(-1.,1.)]
    def score(x):
        au=0.
        for i,table in enumerate(tables):
            val=np.stack([np.interp(x[...,i],nodes,col) for col in table.T],axis=-1)
            au+=x[...,k+i,None]*val/(2*T)
        return j*(yy(au[...,0,None],au[...,1:],G,B,T,dc=DC*x[...,-1,None])@W-CUT)
    x=qmc.scale(qmc.Sobol(2*k+1,seed=SEED+j).random_base2(18),*np.array(bounds).T)
    s=score(x)
    res=differential_evolution(lambda t:score(t.T), bounds, rng=SEED+j, tol=1e-8,
                               vectorized=True, updating='deferred')
    if not res.success:
        raise ArithmeticError(res.message)
    p=res.x if res.fun<s.min() else x[s.argmin()]
    y=means(j,p)
    return dict(sobol_count=len(s),sobol_min=s.min(),x=p,YY=y,
                margin=j*(y@W-CUT),quadrature_delta=max(abs(y-means(j,p,8))))


def limits(n):
    p=(1+CUT)/2
    a=int(binom.ppf(.025,n,p))-1
    b=int(binom.isf(.025,n,p))+1
    assert binom.cdf(a,n,p)<=.025<binom.cdf(a+1,n,p)
    assert binom.sf(b-1,n,p)<=.025<binom.sf(b-2,n,p)
    return a,b


def probabilities(n,s):
    a,b=limits(n)
    p=(1+s)/2
    return binom.sf(b-1,n,p),binom.cdf(a,n,p)


def budget():
    rows=[]
    for n in [500_000,1_000_000,2_000_000,3_000_000,4_000_000,5_000_000,N,
              7_000_000,8_000_000,10_000_000,12_000_000]:
        for eps in [0.,.0001,.0002,.0005]:
            margin=.00170-eps
            gate_failure=np.exp(n*np.log1p(W[1]*np.expm1(-(.005-eps)**2/2)))
            dp,ng=probabilities(n,CUT+margin)
            ndp,g=probabilities(n,CUT-margin)
            a,b=limits(n)
            rows.append(dict(N=n,days=n*T/86400,adverse_YY=eps,G3_max_count=a,DP_min_count=b,
                       shape_DP_min=dp,shape_G3_min=g,gate_fail_upper=gate_failure,
                       correct_lower=max(0.,min(dp,g)-gate_failure),wrong_upper=max(ng,ndp)))
    save("independent_budget.csv",rows)


def simulate(rows, label, y, rng, truth, n=N, reps=100_000):
    """Generate actual multinomial setting totals and conditional parity counts."""
    counts=rng.multinomial(n,abs(W),reps)
    k=rng.binomial(counts,(1+y)/2)
    pos=np.where(W>0,k,counts-k).sum(1)
    ok=2*k[:,1]<(1+GATE)*counts[:,1]
    lo,hi=limits(n)
    dp=pos>=hi
    ga=pos<=lo
    exact=probabilities(n,y@W)
    for v,p in zip([dp,ga],exact):
        if abs(v.sum()-p*reps)>6*np.sqrt(p*(1-p)*reps)+6:
            raise ArithmeticError("sample versus exact distribution")
    dp_count=int((ok&dp).sum())
    ga_count=int((ok&ga).sum())
    rows.append(dict(model=truth,case=label,N=n,reps=reps,Y22=y[0],Y62=y[1],Y102=y[2],
                     score=y@W,DP=dp_count,G3=ga_count,undecided=reps-dp_count-ga_count,
                     gate_failed=int((~ok).sum()),shape_DP=exact[0],shape_G3=exact[1]))


def main():
    OUT.mkdir(exist_ok=True)
    np.testing.assert_allclose(vibration(T),VIB,rtol=1e-9,atol=1e-13)
    assert abs(W.sum())<1e-15 and abs(abs(W).sum()-1)<1e-15
    result=dict(L=L,T=T,D=D,w=W,widths=WIDTH,amplitudes=AMP,cut=CUT,gate=GATE,
                n=N,limits=limits(N),seed=SEED,pilot=pilot(),vib10=VIB)
    rows=[]
    for j,label in [(1,'DP'),(-1,'G3')]:
        nodes,tables,err=grid(j)
        proof=enclose(j,tables,err)
        worst=extremes(j,nodes,tables)
        y=means(j,np.r_[np.ones(len(tables)*2),0])
        a,u=rates(D,L,T,10.,0 if j==1 else 3,16)
        np.testing.assert_allclose(y,yy(a,u,G,B,T),rtol=0,atol=2e-12)
        if worst['margin']<proof['margin'] or worst['quadrature_delta']>1e-10:
            raise ArithmeticError(worst)
        quad=0.
        for i,tab in zip([3] if j==1 else range(3),tables):
            ref=np.array([component(i,m,n=16) for m in nodes[::16]])
            quad=max(quad,abs(tab[::16]/(2*T)-ref).max())
        if quad>1e-10:
            raise ArithmeticError(quad)
        result[label]=dict(enclosure=proof,worst_found=worst,YY=y,score=y@W,quad_delta=quad)
        rng=np.random.default_rng(SEED+j+20)
        edge=worst['YY']
        simulate(rows,"nominal",y,rng,label)
        simulate(rows,"edge",edge,rng,label)
        for eps in [.0001,.0002,.0005]:
            simulate(rows,"edge_bias_"+str(eps),edge-j*np.sign(W)*eps,rng,label)
        for gain in [.99,.95,.90,.80]:
            simulate(rows,"nominal_gain_"+str(gain),gain*y,rng,label)
            simulate(rows,"edge_gain_"+str(gain),gain*edge,rng,label)
        for e in [.00005,.0001,.00018,.0003,.0005,.00075]:
            z=yy(a,u,G,B,T,dc=-j*np.sign(W)*e*(L/5.5)**2)
            simulate(rows,"differential_A_"+str(e),z,rng,label)
        for e in [.05,.1,.25,.5]:
            def moved(d):
                return yy(*rates(d,L,T,10.,0 if j==1 else 3),*environment(d,L,T,VIB),T)
            low,high=moved(D-e),moved(D+e)
            simulate(rows,"distance_endpoints_"+str(e),np.where(j*W*(low-high)<0,low,high),rng,label)
    rng=np.random.default_rng(SEED+30)
    simulate(rows,"environment",yy(0.,0.,G,B,T),rng,"other")
    for k in [4,5,8]:
        simulate(rows,"GL"+str(k),yy(*rates(D,L,T,10.,k),G,B,T),rng,"other")
    # Family covers the two assignment probabilities in all rows, including controls.
    tail=.05/(4*len(rows))
    for row in rows:
        for h in ['DP','G3']:
            m,n=row[h],row['reps']
            row[h+'_lower']=beta.ppf(tail,m,n-m+1) if m else 0.
            row[h+'_upper']=beta.isf(tail,m+1,n-m) if m<n else 1.
    budget()
    save('independent_mc.csv',rows)
    write('independent.json',result)
    print('Checked both parameter boxes and',len(rows),'simulation cases.')


if __name__=='__main__':
    main()
