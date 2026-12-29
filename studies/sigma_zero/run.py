"""Rebuild numerical tables. Run from any directory with Python + NumPy + SciPy."""
import csv
import json
from pathlib import Path
from math import sqrt,pi,erf,exp
import numpy as np
from scipy.optimize import brentq
from physics import (T, R, FRACTION, moments, rates, node, realspace_u,
                     invert_node, environment, K, VIB10)
from estimate import simulate, systematic, inverse_table, DPAIR

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
BASE=927133
ALT=(18.75,21.)


def save(file,rows):
    with (OUT/file).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def reference(L):
    d=node(L)
    z=moments(d,L)
    delta=.0005
    def slope(fn,x):
        return (fn(x+delta)-fn(x-delta))/(2*delta)
    dd=slope(lambda x:rates(x,L)[1],d)
    ds=slope(lambda x:rates(d,L,x)[1],10.)
    result=dict(L_um=L,point_static=node(L,10,0,0),sphere_static=node(L,10,R,0),
                point_udd=node(L,10,0),sphere_udd=d,closest=d-L,surface_gap=d-L-2*R,
                dslope=dd,sslope=ds,dD_dsigma=-ds/dd,est_sigma_point=invert_node(d,L,0),
                realspace_node=brentq(lambda x:realspace_u(x,L),d-1,d+1))
    return dict(**result,**{k:float(v) for k,v in z.items()})


def scan(L):
    grid=np.linspace(15,30,751)
    z=moments(grid,L)
    uc=rates(grid,L,transverse=True)[1]
    roots=[brentq(lambda d:moments(d,L)["v"],grid[i],grid[i+1])
           for i in np.flatnonzero(np.diff(np.sign(z["v"])))]
    rows=[dict(L_um=L,D_um=d,u_transverse=uc[i],**{k:v[i] for k,v in z.items()}) for i,d in enumerate(grid)]
    return rows,roots


def run():
    OUT.mkdir(exist_ok=True)
    records=[reference(l) for l in (2,4,5,5.5,6,7,7.75,8,9,10,12)]
    save("geometry.csv",records)
    scans=[]
    raw={}
    for l in (5.5,7.75,10):
        a,b=scan(l)
        scans.extend(a)
        raw[str(l)]=b
    save("curves.csv",scans)
    tiny=brentq(lambda x:2*erf(x/2)-exp(-x*x/4)*(2*x+x**3/2)/sqrt(pi),1.,3.)
    comp=dict(radius_um=R,small_limit=tiny,
              naive_sigma_L10=node(10)/tiny,raw_nodes_15_to_30=raw,
              raw_inverted_no_noise_L55=[invert_node(d,5.5) for d in raw["5.5"]],
              max_realspace_delta_um=max(abs(r["sphere_udd"]-r["realspace_node"]) for r in records))
    calibration=[]
    for L,ds in ((5.5,DPAIR),(7.75,ALT)):
        for d in ds:
            calibration.append(dict(L_um=L,D_um=d,**{k:float(v) for k,v in moments(d,L).items()}))
    save("settings.csv",calibration)
    save("node_map.csv",[dict(L_um=l,sigma=s,D_um=node(l,s)) for l in (5.5,7.75,10.)
                          for s in np.linspace(8.5,11.5,61)])
    save("inversion.csv",[dict(L_um=l,score_fraction=q,sigma=s)
                         for l,d in ((5.5,DPAIR),(7.75,ALT))
                         for q,s in zip(*inverse_table(l,d))])
    z=ROOT.parent/"path_exchange"/"results"/"candidates.csv"
    if z.exists():
        with z.open(encoding="utf-8-sig") as f:
            source=next(csv.DictReader(f))
        if abs(float(source["c_vib"])-VIB10)>1e-12:
            raise ValueError("vibration baseline has changed")
    print("Geometry checked",comp)
    # Report deterministic transfer errors apart from statistical uncertainty.
    biases=[]
    for key,levels in [("shift",[-.0025,-.001,-.0005,.0001,.0005,.001,.0025]),
                       ("phase",[.02,.05,.10,.15,.20]),("d_error",[.01,.1]),("l_error",[.01,.1])]:
        for v in levels:
            shat=systematic(**{key:v})
            biases.append(dict(changed=key,value=v,sigma_est=shat,bias_um=shat-10))
    save("systematics.csv",biases)
    comp["c_for_01_bias"]=brentq(lambda x:systematic(shift=x)-10.1,0,.0025)
    comp["phase_for_01_bias"]=brentq(lambda x:systematic(phase=x)-9.9,0,.2)
    print("Transfer errors checked")
    # Rows fixed before Monte Carlo. Calibration windows count separately at each D.
    designs=[(5.5,1000,n) for n in (10000,20000,25000,40000,100000,200000,400000,500000)]
    designs += [(5.5,5000,n) for n in (60000,80000,100000,150000,350000,400000,450000)]
    designs += [(7.75,20000,n) for n in (60000,100000,300000,800000,1000000,1200000)]
    stats=[]
    for i,(l,m,n) in enumerate(designs):
        row=simulate(l,n,m,ds=DPAIR if l==5.5 else ALT,reps=100000,test=True,seed=BASE+i)
        stats.append(row)
        print(l,m,n,"accuracy",row["p_abs_050"],row["p_abs_010"],"sign",row["sign_power"])
    save("precision.csv",stats)
    stress=[]
    for i,kw in enumerate([dict(sigma=9.6),dict(sigma=9.8),dict(sigma=10.2),dict(sigma=10.4),
                           dict(residual_c=.0005),dict(residual_c=.001),dict(residual_phase=.1),
                           dict(white=.2),dict(jitter=2e-8)]):
        row=simulate(5.5,450000,5000,reps=60000,seed=BASE+100+i,**kw)
        stress.append(dict(perturbation=str(kw),**row))
    save("stress.csv",stress)
    comp["plans"]=[q for q in stats if (q["L_um"],q["cal_per_D"],q["total_trials"]) in
                   [(5.5,1000,25000),(5.5,5000,100000),(5.5,5000,450000),(7.75,20000,1200000)]]
    (OUT/"summary.json").write_text(json.dumps(comp,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run()
