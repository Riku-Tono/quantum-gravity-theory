"""Stage 1. Generate A measurements and write the frozen holdout predictions."""
from model import *


def run():
    OUT.mkdir(exist_ok=True)
    # These IDs are held apart from all power-study draws.
    demos=[]
    for i,plan in enumerate([LEGACY,PRIMARY]):
        na,ma,nb,mb=plan
        a=observe(true_channels(A),na,ma,1,rng(1,i))
        sigma,f=train(a)
        demos.append(dict(plan=plan,train=a,sigma_A=sigma[0],D_A=f[0,0],D_B_pred=f[0,1],
                          Z_B_pred=f[0,2:4],Z_stationary=f[0,4:6],prediction=f[0],
                          validation_rng=[BASE_SEED,2,i],
                          validation_cov=predictive_cov(plan)))
    lock=dict(configuration=dict(A=A,B=B,DA=DA,DB=DB,T=T,R=R,sigma_design=NOMINAL,
              null_grid=NULL_GRID,alpha=ALPHA,plans=PLANS,nominal_repeats=REPS,
              null_repeats=NULL_N,seed=BASE_SEED),
              sources={p.name:sha(p) for p in (HERE/'model.py',HERE/'freeze.py',
                                              SRC/'physics.py',SRC/'estimate.py')},
              choices=['Both signs by intersection of one-sided tests',
                       'Stationary rejection by upper 5% rank on the most conservative null grid point',
                       'Predictive discrepancy diagnostic at chi-square(2) 95%'],
              examples=demos)
    path=OUT/'locked.json'
    write_json(path,lock)
    (OUT/'locked.sha256').write_text(sha(path)+'\n',encoding='ascii')
    print(sha(path))
    for v in demos:
        print(v['plan'],v['sigma_A'],v['prediction'])


if __name__=='__main__':
    run()
