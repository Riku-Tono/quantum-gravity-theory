"""Stage 2. Compare independently simulated holdout counts with the saved forecasts."""
import csv
import math
from model import *


def check_lock():
    path=OUT/'locked.json'
    if (OUT/'locked.sha256').read_text().strip()!=sha(path):
        raise RuntimeError("Forecast file changed")
    lock=json.loads(path.read_text(encoding='utf-8'))
    for name,digest in lock['sources'].items():
        root=SRC if name in ('physics.py','estimate.py') else HERE
        if sha(root/name)!=digest:
            raise RuntimeError("Source changed after forecast: "+name)
    return lock


def save(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def describe(plan):
    na,ma,nb,mb=plan
    return dict(NA=na,mA=ma,NB=nb,mB=mb,total_main=na+nb,cal_windows=2*(ma+mb),
                serial_days=(na+nb+2*(ma+mb))*T/86400)


def stage_A(plan,table,sigma,size,random):
    na,ma,_,_=plan
    return train(observe(true_channels(A,sigma),na,ma,size,random),table)


def stationary(plan,table,i):
    """Independent Monte Carlo rank reference for each point on the no-shift grid."""
    _,_,nb,mb=plan
    series=[]
    for j,s in enumerate(NULL_GRID):
        _,f=stage_A(plan,table,s,NULL_N,rng(10,i,j))
        b=observe(true_channels(B,s,stationary=True),nb,mb,NULL_N,rng(11,i,j))
        series.append(np.where(np.isfinite(f[:,0]),contrast(f,b['z']),-np.inf))
    order=math.ceil((1-ALPHA)*(NULL_N+1))-1
    limits=np.partition(series,order,axis=1)[:,order]
    return np.array(series),limits


def rank_p(null,c):
    return float(np.max((1+(null>=c).sum(axis=1))/(NULL_N+1)))


def diagnostics(f,b,plan,cut,cov):
    _,_,nb,mb=plan
    ok=np.isfinite(f[:,0]) & (f[:,2]>0) & (f[:,3]<0)
    both=ok & joint_sign_rejection(b['k'],nb//2,b['ph'],b['mh'],mb)
    z=b['z']
    shift=ok & (contrast(f,z)>cut)
    q=discrepancy(f,z,cov)
    compatible=ok & (q<=chi2.ppf(.95,2))
    return both,shift,compatible,q


def example(v,i,null,cut):
    """This code reads the frozen predictions and never calls train or inverse_table."""
    plan=v['plan']
    _,_,nb,mb=plan
    f=np.array([v['prediction']])
    b=observe(true_channels(B),nb,mb,1,np.random.default_rng(v['validation_rng']))
    cov=np.array(v['validation_cov'])
    both,shift,compatible,q=diagnostics(f,b,plan,cut,cov)
    c0=float(contrast(f,b['z'])[0])
    d=secant(f,b['z'])[0]
    return dict(**describe(plan),sigma_A=v['sigma_A'],D_A=v['D_A'],D_pred=v['D_B_pred'],
                shift_pred=v['D_B_pred']-v['D_A'],Z_pred=v['Z_B_pred'],Z_stationary=v['Z_stationary'],
                holdout=b,Z_obs=b['z'][0],joint_sign=both[0],C0=c0,cut=cut,
                p_stationary=rank_p(null,c0),reject_stationary=shift[0],Q=q[0],
                p_predictive_approx=chi2.sf(q[0],2),compatible=compatible[0],
                distance_readout=d if np.isfinite(d) else None,readout_minus_forecast=d-f[0,1],
                se_residual=np.sqrt(np.diag(cov)))


def interval(a):
    a=a[np.isfinite(a)]
    return [float(x) for x in np.quantile(a,[.025,.5,.975])]


def evaluate(plan,table,size,cut,cov,index,sigma=10.,dc=0.,phase=0.,stationary_model=False):
    _,_,nb,mb=plan
    s,f=stage_A(plan,table,sigma,size,rng(20,index))
    b=observe(true_channels(B,sigma,stationary_model,dc,phase),nb,mb,size,rng(21,index))
    both,move,comp,q=diagnostics(f,b,plan,cut,cov)
    error=secant(f,b['z'])-f[:,1]
    dp=node(B,sigma)
    return dict(**describe(plan),sigma=sigma,dc_B=dc,phase_B=phase,reps=size,
                rng_index=index,stationary=stationary_model,
                train_valid=np.isfinite(s).mean(),
                predicted_inside=np.mean((f[:,1]>DB[0])&(f[:,1]<DB[1])),
                pred_sd=np.nanstd(f[:,1]),pred_q025=interval(f[:,1])[0],
                pred_q975=interval(f[:,1])[2],pred_within_0p1=np.mean(np.abs(f[:,1]-dp)<.1),
                secant_valid=np.isfinite(error).mean(),resid_q025=interval(error)[0],
                resid_q975=interval(error)[2],sign_power=both.mean(),
                move_power=move.mean(),compatibility=comp.mean(),
                sign_and_move=(both&move).mean(),all_three=(both&move&comp).mean())


def run():
    lock=check_lock()
    table=make_map()
    actual=forecast(10.)
    power,examples,stress,controls,thresholds=[],[],[],[],[]
    for i,plan in enumerate(PLANS):
        null,limits=stationary(plan,table,i)
        cut=float(max(limits))
        cov=predictive_cov(plan)
        thresholds.append(dict(**describe(plan),critical=cut,**{f'q95_{s}':x for s,x in zip(NULL_GRID,limits)}))
        for j,demo in enumerate(lock['examples']):
            if tuple(demo['plan'])==plan:
                examples.append(example(demo,j,null,cut))
        row=evaluate(plan,table,REPS,cut,cov,i)
        power.append(row)
        print(plan,*[round(float(row[key]),5) for key in ('sign_power','move_power','compatibility','all_three')])
        if plan in (PRIMARY,LEGACY):
            for j,s in enumerate((9.9,9.95,10.,10.05,10.1)):
                controls.append(evaluate(plan,table,40000,cut,cov,1000+i*10+j,
                                         sigma=s,stationary_model=True))
            for j,kw in enumerate([dict(sigma=9.9),dict(sigma=10.1),dict(dc=.00018),
                                   dict(dc=-.00018),dict(dc=.0005),dict(dc=-.0005),
                                   dict(dc=.001),dict(phase=.10)]):
                stress.append(evaluate(plan,table,40000,cut,cov,2000+i*10+j,**kw))
    save('power.csv',power)
    save('null_check.csv',controls)
    save('sensitivity.csv',stress)
    save('thresholds.csv',thresholds)
    write_json(OUT/'validation.json',dict(frozen_sha=sha(OUT/'locked.json'),
               inputs=lock['configuration'],truth=actual,examples=examples))
    print('Locked examples',json.dumps(examples,default=jsonable))
    grid=np.linspace(18.4,21.35,296)
    a=moments(grid,A)['corrected']
    b=moments(grid,B)['corrected']
    pred=moments(grid,B,examples[-1]['sigma_A'])['corrected']
    b0=moments(grid+examples[-1]['shift_pred'],B,examples[-1]['sigma_A'])['corrected']
    save('curves.csv',[dict(D=d,A_nominal=x,B_nominal=y,B_forecast=k,B_stationary=p)
                       for d,x,y,k,p in zip(grid,a,b,pred,b0)])
    check_lock()


if __name__=='__main__':
    run()
