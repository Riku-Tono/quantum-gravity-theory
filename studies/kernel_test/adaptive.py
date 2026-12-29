"""Adapt the seven-observable check using independent pilot and calibration data.
All counts are newly sampled. The calibration sensor is hypothetical.
"""
import json
import numpy as np
from scipy.stats import beta
import width_bound as wb
from spatial import rates, environment, OUT
from design import write, save

SIGMA=np.linspace(9.9,10.1,21)
PILOT=4_000_000
TWO_T=2*wb.T
BAND=.00075
SEED=3012202613
REPS=50_000
# Columns are validation shots and reference windows. Zero windows = known background.
PLANS=[(40_000_000,0),(50_000_000,4_000_001)]
RHO=.00108
G,B=[float(x[-1]) for x in environment(wb.D,wb.L)]


def calibration_bound(windows):
    """Two-sided chi-square sub-gamma bound for the independent sensor."""
    if not windows:
        return 0.
    k=windows-1
    v=(G**2+(abs(B)+BAND)**2)/k
    c=(G+abs(B)+BAND)/k
    q=np.log(2/.01)
    return np.sqrt(2*v*q)+c*q


def verify_centres():
    V,_=wb.grid()
    centres=[]
    reports=[]
    previous=wb.RHO
    try:
        wb.RHO=RHO
        for s in SIGMA:
            r=np.r_[*rates(wb.D,wb.L,width=s,n=16)]
            reports.append(dict(sigma=s,**wb.separate(V,r)))
            centres.append(wb.raw(r))
    finally:
        wb.RHO=previous
    centres=np.array(centres)
    if not np.all(np.diff(centres[:,0])>0):
        raise ArithmeticError("pilot prediction is not ordered")
    return centres,reports


def reference(rng,windows,dc,bias):
    if windows==0:
        if dc or bias:
            raise ValueError("known nominal environment")
        return np.zeros((REPS,1))
    k=windows-1
    pos,neg=rng.chisquare(k,(2,REPS,1))/k
    c=B+dc+bias
    if abs(c)>G:
        raise ValueError("invalid reference covariance")
    return np.clip(((G+c)*pos-(G-c)*neg)/2-B,-BAND,BAND)


def adjusted(au,dc,estimate):
    """Exact marginal parity means after randomizing the axis for every shot."""
    atten=np.exp(-TWO_T*abs(estimate))
    g,b=environment(wb.D,wb.L)
    e=np.exp(-TWO_T*(au[0]+g))
    z=TWO_T*(au[1:]+b+dc-estimate)
    return atten*np.column_stack([e[-1]*np.cosh(z[:,-1]),e*np.sinh(z)])


def run_one(n,windows,centres,case,au,sigma,dc,bias,idx):
    rng=np.random.default_rng([SEED,idx])
    estimate=reference(rng,windows,dc,bias)
    eps=calibration_bound(windows)
    atten=np.exp(-TWO_T*abs(estimate[:,0]))
    means=adjusted(au,dc,estimate)
    # Select exactly one centre using a separate setting sample. No pilot shot
    # or simulated calibration window enters the held-out seven counts.
    x=(2*rng.binomial(PILOT,(1+means[:,0])/2)/PILOT-1)/atten
    chosen=np.argmin(abs(x[:,None]-centres[:,0]),axis=1)
    n_i=np.rint(n*wb.P).astype(int)
    assert n_i.sum()==n
    y=2*rng.binomial(n_i,(1+means)/2)/n_i-1
    stat=np.linalg.norm((y-centres[chosen]*atten[:,None])*np.sqrt(wb.P),axis=1)
    alpha=.04 if windows else .05
    cut=atten*(RHO-TWO_T*eps)-np.sqrt(2*np.log(1/alpha)/n)
    hits=int(sum(stat<cut))
    return dict(case=case,sigma=sigma,dc=dc,sensor_bias=bias,N_pilot=PILOT,N_test=n,
                windows=windows,days=wb.T*(PILOT+n+windows)/86400,reps=REPS,
                cal_error_bound=eps,cal_misses=int(sum(abs(dc-estimate[:,0])>eps)),
                min_cut=cut.min(),max_cut=cut.max(),reject_G3=hits,undecided=REPS-hits,
                selected_sigma_mean=SIGMA[chosen].mean(),
                selection_rmse=np.sqrt(np.mean((SIGMA[chosen]-sigma)**2)) if case=='DP' else '')


def main():
    centres,reports=verify_centres()
    from mimic import mix
    pars=json.loads((OUT/'mimic.json').read_text())['six']
    fitted=mix(np.r_[pars['widths'],pars['amplitudes']],wb.D)
    rows=[]
    for n,windows in PLANS:
        def add(label,au,s,dc,bias=0.):
            rows.append(run_one(n,windows,centres,label,au,s,dc,bias,len(rows)))
        for dc in ([-BAND,0.,BAND] if windows else [0.]):
            for s in [9.9,9.905,9.95,9.995,10.,10.005,10.05,10.095,10.1]:
                add('DP',np.r_[*rates(wb.D,wb.L,width=s,n=16)],s,dc)
            add('G3_refitted',fitted,'',dc)
            for k in [3,8]:
                add('GL'+str(k),np.r_[*rates(wb.D,wb.L,components=k,n=16)],'',dc)
        if windows:
            for bias in [-.0003,-.0001,-.00005,.00005,.0001,.0003]:
                add('DP',np.r_[*rates(wb.D,wb.L,n=16)],10.,0.,bias)
                add('G3_refitted',fitted,'',0.,bias)
    p=.05/(2*len(rows))
    for row in rows:
        h=row['reject_G3']
        row['lower']=beta.ppf(p,h,REPS+1-h) if h else 0.
        row['upper']=beta.isf(p,h+1,REPS-h) if h<REPS else 1.
    save('adaptive.csv',rows)
    write('adaptive.json',dict(centres=centres,checks=reports,seed=SEED,reps=REPS,
                               sensor_g=G,sensor_b=B,dc_limit=BAND))
    for n,m in PLANS:
        subset=[r for r in rows if r['windows']==m and r['case']=='DP' and not r['sensor_bias']]
        print(n,m,len(subset),min(r['reject_G3'] for r in subset),min(r['lower'] for r in subset))


if __name__=='__main__':
    main()
