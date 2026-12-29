"""Supplementary checks of the residual grid and independent reference only."""
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from experiment import OUT,PLAN,RAWS,LAYOUT,d,monitor,end_times
from analyze import save

# Extra reference-only simulation. No main data enter the coverage estimate.
TRIALS=180000
STUDY=[(raw,m) for raw in RAWS for m in (130,135)]+[(.00075,m) for m in (129,132,133,134)]
def trial(arg):
    i,(c,m)=arg
    seed=681700+i
    rng=np.random.default_rng(seed)
    k=bad_count=0
    for j in range(0,TRIALS,400):
        n=min(400,TRIALS-j)
        # Exact marginal of the instantaneous final drift at B-right, before the two extra blocks.
        last=PLAN.q*np.sqrt(LAYOUT[0]["cycle_h"]/24)*rng.standard_normal((4,n,PLAN.cycles))
        hat,bad=monitor(last,c,m,rng)
        k+=int(((c-hat>=-.00015)&(c-hat<=.00053)&~bad).sum())
        bad_count+=int(bad.sum())
    left,right=d.limits(k,TRIALS,.05/(2*len(STUDY)))
    return dict(raw=c,**end_times(m),seed=seed,n=TRIALS,invalid=bad_count,k=k,coverage=k/TRIALS,
                lower=left,upper=right,passed=left>=.95)

def simultaneous():
    # Widen the family to *every* explored fixed-residual point. No interpolation in this check.
    with (OUT/"profile.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    out=[]
    for v in sorted(set(float(r["residual"]) for r in rows)):
        group=[r for r in rows if float(r["residual"])==v]
        record=dict(residual=v,residual_B=v*(7.75/5.5)**2,tests=3*len(rows))
        for key in ("fp","power","accuracy"):
            values=[]
            for row in group:
                n=int(row["n"])
                count=round(float(row[key])*n)
                values.append(d.limits(count,n,.05/(3*len(rows)))[int(key=="fp")])
            record[key+"_bound"]=(max if key=="fp" else min)(values)
        record["passed"]=record["fp_bound"]<=.05 and record["power_bound"]>=.9 and record["accuracy_bound"]>=.95
        out.append(record)
    save("grid_check.csv",out)
    return out

if __name__=="__main__":
    ok=[r["residual"] for r in simultaneous() if r["passed"]]
    print("Simultaneous grid",min(ok),max(ok),len(ok))
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(trial,enumerate(STUDY)))
    save("reference_check.csv",rows)
    for r in rows:
        print(r["raw"],r["m"],r["coverage"],r["lower"],r["upper"])
