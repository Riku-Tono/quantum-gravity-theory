"""Design search and deterministic evaluation before independent sampling."""
import csv
import json
from itertools import product
from math import exp, sqrt, pi
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
from spatial import OUT,K,VIB5,basis,average,rates,environment,yy,vibration

TIMES = [1.,1.25,1.5,1.75,2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.,7.]
LENS = [4.,5.,5.5,6.,7.,7.75,8.,9.,10.,11.,12.,13.,14.]
# Rounded designs from a pilot minimax linear program. Entries are fixed
# before computing operating characteristics. Each sign refers to raw YY.
PLANS = {
    'base': (5.5,5.,[22,36,59,97],[80,-179,420,-321]),
    'short': (7.75,2.5,[22,36,59,98],[90,-180,410,-320]),
    'fast': (12.,1.,[25,38,59,95],[95,-224,405,-276]),
    'tail': (5.5,5.,[118,214],[-500,500])
}
NAMES=['DP','G3']
BAND=.00075
SEED=3091721


def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False,
        default=lambda v: v.tolist())+'\n',encoding='utf-8')


def optimize(matrix):
    # One positive and one negative half-budget, maximizing the smaller
    # of DP and -G3 means across all training cases.
    k=matrix.shape[1]
    eq=np.array([np.r_[np.ones(k),-np.ones(k),0],np.r_[np.ones(k*2),0]])
    r=linprog(np.r_[np.zeros(2*k),-1],
              np.c_[-matrix,matrix,np.ones(len(matrix))],np.zeros(len(matrix)),
              eq,[0,1],method='highs')
    if not r.success:
        raise ArithmeticError(r.message)
    return -r.fun,r.x[:k]-r.x[k:2*k]


def scan(vib):
    rows=[]
    for L in LENS:
        ds=np.arange(max(22,int(L)+13),151,2)
        cached={(j,s):basis(ds,L,s,j) for j in (0,3) for s in np.linspace(9.5,10.5,5)}
        for t in TIMES:
            g,b=environment(ds,L,t,vib[t])
            train=[]
            for (j,s),(a0,u0) in cached.items():
                a,u=average(a0,t),average(u0,t)
                for f,e in product([.9,1.1],[-BAND,BAND]):
                    train.append((1 if j==0 else -1)*yy(a,u,g,b,t,f,e*(L/5.5)**2))
            v,w=optimize(np.array(train))
            sel=np.where(abs(w)>1e-7)[0]
            ys=[yy(average(cached[j,10.][0],t),average(cached[j,10.][1],t),g,b,t) for j in (0,3)]
            delta=abs(ys[0]-ys[1])
            rows.append(dict(L=L,T=t,vib10=vib[t],grid_size=len(ds),training_margin=v,
                            approx_days_95=t*(3.604818/v)**2/86400,
                            distances=' '.join(map(str,ds[sel])),
                            weights=' '.join(f'{z:.7f}' for z in w[sel]),
                            best_fixed_D=int(ds[delta.argmax()]),fixed_abs_gap=delta.max()))
    save('search.csv',rows)
    return dict(best_margin=max(rows,key=lambda r:r['training_margin']),
                best_time=min(rows,key=lambda r:r['approx_days_95']))


def curve(vib):
    rows=[]
    for name in ('base','short','fast'):
        L,t,_,_=PLANS[name]
        ds=np.arange(max(18.,L+10),300.01,.25)
        g,b=environment(ds,L,t,vib[t])
        a,u=rates(ds,L,t,10,0)
        c,h=rates(ds,L,t,10,3)
        x,y=yy(a,u,g,b,t),yy(c,h,g,b,t)
        for i,d in enumerate(ds):
            rows.append(dict(plan=name,D=d,u_DP=u[i],u_G3=h[i],g=g[i],b=b[i],
                        YY_DP=x[i],YY_G3=y[i],diff=x[i]-y[i]))
    save('distance.csv',rows)


def points(plan,j,vib,s=10.,scale=1.,dc=0.,n=8):
    L,t,d,wt=PLANS[plan]
    a,u=rates(d,L,t,s,j,n)
    g,b=environment(d,L,t,vib,n)
    return yy(a,u,g,b,t,scale,dc*(L/5.5)**2)


def symmetric(n):
    # Both tails are controlled at .025 at a zero mean, strict inequalities.
    k=int(binom.isf(.025,n,.5))+1
    assert binom.sf(k-1,n,.5)<=.025 and binom.sf(k-2,n,.5)>.025
    return k


def operating(n,margin):
    k=symmetric(n)
    p=(1+margin)/2
    return binom.sf(k-1,n,p),binom.cdf(n-k,n,p)


def range_check(plan,vib,j,ds=.0005,df=.01,nc=5):
    """Evaluate a box in (width, strength, common residual). Evaluate in
    batches to bound temporary allocations. Interpolation remainder separate.
    """
    L,t,d,wt=PLANS[plan]
    g,b=environment(d,L,t,vib)
    widths=np.linspace(9.5,10.5,round(1/ds)+1)
    strengths=np.linspace(.9,1.1,round(.2/df)+1)
    errors=np.linspace(-BAND,BAND,nc)
    ds,df=np.max(np.diff(widths)),np.max(np.diff(strengths))
    w=np.asarray(wt)/1000
    sig=1 if j==0 else -1
    # Same smooth rates as the original DP and positive GL mixture.
    a,u=zip(*(rates(d,L,t,s,j) for s in widths))
    a=np.asarray(a)[:,None,None,None]
    u=np.asarray(u)[:,None,None,:]
    if (a-np.abs(u)).min() <= (4*K/(sqrt(pi)*9.5**2))*ds/2:
        raise ArithmeticError("positivity check")
    z=yy(a,u,g,b,t,strengths[None,:,None,None],
         errors[None,None,:,None]*(L/5.5)**2)
    values=(z@w)*sig
    i,k,l=np.unravel_index(np.argmin(values),values.shape)
    # Scalar interpolation in each variable, tensor grid. No claim of
    # directed rounding or of enclosure of quadrature error.
    first=2*t*1.1*4*K/(sqrt(pi)*9.5**2)
    second=first*8/9.5
    curvature=(first**2+second)*ds**2/8
    curvature+=4*exp(-2)/.9**2*df**2/8
    curvature+=(2*t*(L/5.5)**2)**2*(2*BAND/(nc-1))**2/8
    delta=np.max(np.abs(points(plan,j,vib,widths[i],strengths[k],errors[l],16)-z[i,k,l]))
    if delta>1e-10:
        raise ArithmeticError(delta)
    return dict(model=NAMES[j//3],nominal_YY=points(plan,j,vib),
                nominal_score=float(w@points(plan,j,vib)),grid_cases=values.size,
                max_second_YY=float(z[...,1].max()+curvature),
                min_margin=values.min(),min_width=widths[i],min_strength=strengths[k],
                min_dc=errors[l],interpolation=curvature,adjusted=values.min()-curvature,
                quadrature_check=delta)


def main():
    OUT.mkdir(exist_ok=True)
    vib={t:vibration(t) for t in TIMES}
    if abs(vib[5.]-VIB5)>1e-11:
        raise ArithmeticError('vibration mismatch')
    save('vibration.csv',[dict(t=t,vib10=v) for t,v in vib.items()])
    best=scan(vib)
    curve(vib)
    specs={}
    budget=[]
    for key,(L,t,d,wt) in PLANS.items():
        assert sum(wt)==0 and sum(map(abs,wt))==1000
        cases=[range_check(key,vib[t],j) for j in [0,3]]
        worst=min(x['adjusted'] for x in cases)
        specs[key]=dict(L=L,T=t,D=d,weights=np.array(wt)/1000,vib10=vib[t],
                        models=cases,worst=worst)
        for n in [150000,300000,500000,1000000,1500000,2000000,2500000,3000000,4000000,6000000,10000000,20000000,40000000]:
            for label,m in [('DP',cases[0]['nominal_score']),('G3',-cases[1]['nominal_score']),
                            ('box',worst),('box_extra_0.0005',worst-.0005)]:
                good,bad=operating(n,m)
                budget.append(dict(plan=key,N=n,days=t*n/86400,case=label,margin=m,cut=symmetric(n),
                                   correct=good,wrong=bad,undecided=max(0,1-good-bad)))
        print(key,worst,[x['nominal_score'] for x in cases],flush=True)
    save('budget.csv',budget)
    write('design.json',dict(seed=SEED,training=best,plans=specs))


if __name__=='__main__':
    main()
