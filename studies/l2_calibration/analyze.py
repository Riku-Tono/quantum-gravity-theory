"""Transform cached raw amplitudes; no re-fit to either measured endpoint of B."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import time
import zipfile
import json
import csv
import numpy as np
from experiment import (OUT,RAWS,SIGMAS,PLAN,LAYOUT,hardware,SITE,K,T,CUT,SCALE,d,
                        events,metrics,setup,end_times)
from draws import CACHE,EDGES,ARMS,CHECK_M,FAMILY,N,design
from precision import sizing,sd_stationary

def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def prepare():
    setup()
    ref=hardware(SITE,np.zeros(4))
    save("stationary.csv",[sizing(neg,.00053,*ref,c,reserve=b)
                           for neg in (-.0001,-.00015,-.0002,-.00053)
                           for b in (0.,.00005) for c in RAWS])
    save("schedule.csv",[end_times(m) for m in (0,*ARMS)])

def bridge(rowset,side):
    # Locate the first loss of a criterion going away from zero, for diagnosis only.
    rows=sorted([r for r in rowset if side*r["residual"]>=0],key=lambda r:abs(r["residual"]))
    margins=lambda r:np.array([.05-r["fp"],r["power"]-.90,r["accuracy"]-.95])
    if np.min(margins(rows[0]))<0:
        raise ArithmeticError("zero residual already outside the design")
    for x,y in zip(rows,rows[1:]):
        a,b=margins(x),margins(y)
        if np.min(b)<0:
            u=np.ones(3)*2
            mask=b<0
            u[mask]=a[mask]/(a[mask]-b[mask])
            j=int(np.argmin(u))
            c=x["residual"]+u[j]*(y["residual"]-x["residual"])
            return dict(side=side,criterion=["fp","power","accuracy"][j],near=x["residual"],
                        far=y["residual"],estimate_A=c,estimate_B=SCALE*c)
    raise ArithmeticError("grid too narrow")

def analyze(i):
    c=RAWS[i]
    with np.load(CACHE/f"run{i}.npz") as z:
        if float(z["raw"])!=c or str(z["config"])!=json.dumps(design()):
            raise RuntimeError("stale simulation")
        pair=z["pair"]
        bad=z["bad"]
        hats={m:z[f"hat{m}"] for m in ARMS}
        flags={m:z[f"fail{m}"] for m in ARMS}
    ref=hardware(SITE,np.zeros(4))
    fixed,random,cov,grid,bounds,stress=[],[],[],[],[],[]
    for m in ARMS:
        vals=c-hats[m]
        for neg in (-.0001,-.00015,-.0002):
            passed=((vals>=neg)&(vals<=.00053)&~flags[m])
            low=d.limits(int(passed.sum()),N[i],.05/(len(RAWS)*len(ARMS)*3))[0]
            cov.append(dict(raw=c,m=m,neg=neg,pos=.00053,n=N[i],count=int(passed.sum()),
                            mean=vals.mean(),sd=vals.std(),stationary_sd=sd_stationary(*ref,c,K,m),
                            coverage=passed.mean(),lower=low,**{k:v for k,v in end_times(m).items() if k!="m"}))
    for j,sigma in enumerate(SIGMAS):
        p=np.ascontiguousarray(pair[:,j])
        labels=dict(raw=c,sigma=sigma)
        for t in EDGES:
            fixed.append(dict(**labels,residual=t,residual_B=SCALE*t,
                              **metrics(p,c-t,sigma,bad,FAMILY)))
        for m in ARMS:
            random.append(dict(**labels,**end_times(m),confirmed=m in CHECK_M,
                           **metrics(p,hats[m],sigma,bad|flags[m],FAMILY if m in CHECK_M else 1)))
        for m in (10,150,320):
            for bias in (-.0001,.0001):
                stress.append(dict(**labels,m=m,bias=bias,
                                   **metrics(p,hats[m]+bias,sigma,bad|flags[m],54)))
        # This profile uses the same campaigns at all residuals (common random numbers).
        # It does not add independent trials for the predeclared limits above.
        subset=[]
        for v in sorted(set(range(-750,751,25))|{530,540,545,555,560,570,580,-530,-540,-545,-555,-560,-570,-580}):
            r=v/1.e6
            (fp,power,acc,both),err,ok=events(p,c-r,sigma,bad)
            subset.append(dict(**labels,residual=r,n=len(p),fp=fp.mean(),power=power.mean(),
                               accuracy=acc.mean(),both=both.mean(),bias_um=err[ok].mean()))
        grid.extend(subset)
        for sign in (-1,1):
            bounds.append(dict(**labels,**bridge(subset,sign)))
    print("completed",i,flush=True)
    return fixed,random,cov,grid,bounds,stress

def extremes(rows,keys):
    out=[]
    for p,v in keys:
        selected=[r for r in rows if r[p]==v]
        def worst(k,fn):
            return fn(r[k] for r in selected)
        out.append(dict(value=v,fp=worst("fp",max),power=worst("power",min),accuracy=worst("accuracy",min),
                        fp_upper=worst("fp_bound",max),power_lower=worst("power_bound",min),
                        accuracy_lower=worst("accuracy_bound",min),both=worst("both",min),
                        passed=all(r["passed"] for r in selected)))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=2)
    ap.add_argument("--wait",action="store_true",help="allow overlap with generation in a fresh directory")
    args=ap.parse_args()
    prepare()
    def when_ready(i):
        if args.wait:
            deadline=time.monotonic()+900
            while not zipfile.is_zipfile(CACHE/f"run{i}.npz"):
                if time.monotonic()>deadline:
                    raise TimeoutError(i)
                time.sleep(2)
        return analyze(i)
    with ThreadPoolExecutor(args.jobs) as pool:
        outputs=list(pool.map(when_ready,(2,1,0)))[::-1]
    fixed,random,cov,grid,bounds,stress=[sum(group,[]) for group in zip(*outputs)]
    for name,arr in zip(["fixed","random","coverage","profile","edges","bias"],[fixed,random,cov,grid,bounds,stress]):
        save(name+".csv",arr)
    a=extremes(fixed,[("residual",t) for t in EDGES])
    b=extremes(random,[("m",m) for m in CHECK_M])
    summary=dict(fixed=a,random=b,raw=RAWS,sigma=SIGMAS,scale=SCALE,cut=CUT,family=FAMILY,
                 approx_lower=max(r["estimate_A"] for r in bounds if r["side"]<0),
                 approx_upper=min(r["estimate_A"] for r in bounds if r["side"]>0),
                 invalid=sum(r["invalid"] for r in fixed+random))
    d.pp.write_json(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=1,default=d.pp.jsonable))

if __name__=="__main__":
    main()
