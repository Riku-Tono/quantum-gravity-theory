"""Validation and sensitivity runs. No external data or network needed."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace, asdict
import argparse
import csv
import json
import platform
import scipy
from drift import (Case, simulate, timeline, timing, split_counts, OUT, PLANS, ph, pp,
                   mapping, est, equipment, intrinsic, np)

def save(file,rows):
    with (OUT/file).open("w",encoding="utf-8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def runall(items,jobs):
    # Precompute small lookup tables before starting independent worker streams.
    mapping()
    est.inverse_table(pp.A,pp.DA)
    equipment()
    for v in set(x.sigma for _,x,_,_,_ in items):
        intrinsic(v)
    def one(row):
        tag,x,n,seed,family=row
        record=dict(label=tag,**simulate(x,n,seed,family))
        print(f"{tag:26s}",*(f"{record[k]*100:8.4f}" for k in ["fp","power","accuracy","both"]),flush=True)
        return record
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one,items))

def schedule(tag,x):
    ny,nx=split_counts(x)
    out=[]
    for r in timeline(x):
        i=r["i"]
        main=r["role"]=="main"
        out.append(dict(label=tag,**r,YY=int(ny[i]) if main else 0,XX=int(nx[i]) if main else 0))
    return out

# Same decided boundary even for the larger plan. Do not use the looser 7M cut.
BASE=Case()
LARGE=replace(BASE,plan="large",cut=BASE.threshold)
CONFIRM=[
    ("base100", BASE, 240000),
    ("large99", replace(LARGE,sigma=9.9), 120000),
    ("large100", LARGE, 120000),
    ("large101", replace(LARGE,sigma=10.1), 120000),
    ("base40", replace(BASE,cycles=40), 180000),
    ("reduced_sharing", replace(LARGE,rho=.5,carry=.8), 120000),
]
def scans():
    rows=[]
    def add(name,case,n=24000):
        rows.append((name,case,n))
    for order in ["front","local","bracket"]:
        for k in (10,20,40,100):
            if order=="bracket" and k in (40,100):
                continue
            add(f"{order}{k}",replace(BASE,order=order,cycles=k),40000 if k<=40 else 24000)
    for q in [0.,.01,.10]:
        for order in ["front","bracket"]:
            add(f"{order}_q{q:.2f}",replace(BASE,order=order,q=q))
    for v in [9.9,10.1]:
        add(f"base_{v}",replace(BASE,sigma=v),40000)
    for rho in [0.,.5]:
        add(f"share_{rho}",replace(BASE,rho=rho))
    for sign in (-1,1):
        for order in ["front","bracket"]:
            add(f"{order}_slope{sign}",replace(BASE,order=order,slope=sign*.01))
        add(f"L2_{sign}",replace(LARGE,dc=.0003*sign))
    add("loose",replace(LARGE,static=2))
    add("slow_change",replace(LARGE,overhead=600))
    add("within_block",replace(LARGE,moment=True),40000)
    add("no_walk_no_bias",replace(BASE,q=0.,static=0.))
    return rows

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=["confirm","scan","all"],default="all",nargs="?")
    arg.add_argument("--jobs",type=int,default=3)
    opt=arg.parse_args()
    OUT.mkdir(exist_ok=True)
    for stage in ("confirm","scan"):
        if opt.stage not in (stage,"all"):
            continue
        check=stage=="confirm"
        rows=CONFIRM if check else scans()
        cases=[(name,x,n,(341000 if check else 617000)+i,len(rows) if check else 1)
               for i,(name,x,n) in enumerate(rows)]
        lock=[dict(label=name,**asdict(x),threshold=x.threshold,shots=PLANS[x.plan],
                   reps=n,seed=seed,family=family) for name,x,n,seed,family in cases]
        pp.write_json(OUT/(stage+"_design.json"),lock)
        res=runall(cases,opt.jobs)
        save(stage+".csv",res)
        if check:
            save("schedule.csv",schedule("base100",BASE)+schedule("large100",LARGE)+
                 schedule("base40",replace(BASE,cycles=40)))
            s=dict(versions=[platform.python_version(),np.__version__,scipy.__version__],
                   alpha=.05,claims=len(cases)*3,threshold=BASE.threshold,
                   zero_A=ph.node(pp.A,10.),zero_B=ph.node(pp.B,10.),
                   results={row["label"]:row for row in res})
            pp.write_json(OUT/"summary.json",s)

if __name__=="__main__":
    main()
