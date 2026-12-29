"""One schedule, independent replicate streams. Cached arrays go only under tmp/."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import time
import numpy as np
from experiment import (ROOT,OUT,RAWS,SIGMAS,CUT,generate,setup,end_times,K,CHUNK,SCALE)
CACHE=ROOT/"tmp"/"l2_mc"
# Frozen prior to generating the independent confirmation ensemble.
N=(320000,210000,210000)
SEEDS=(6141301,6141302,6141303)
ARMS=(7,8,9,10,150,320)
EDGES=(-.0002,-.00015,-.0001,0.,.00053)
CHECK_M=(8,9,10,150,320)
FAMILY=len(RAWS)*len(SIGMAS)*(len(EDGES)+len(CHECK_M))

def design():
    return dict(raw_A=RAWS,sigma_um=SIGMAS,n_per_sigma=N,seed=SEEDS,
                fixed_residuals_A=EDGES,arms=ARMS,confirmed_arms=CHECK_M,scenarios=FAMILY,
                mc_alpha_per_rate=.05/(3*FAMILY),scale_B=SCALE,cut=CUT,cycles=K,
                chunk=CHUNK,plans=[end_times(m) for m in (0,*ARMS)])

def generate_one(i):
    t=time.time()
    x,b,h,f=generate(N[i],RAWS[i],SEEDS[i],ARMS)
    values=dict(pair=x,bad=b,config=json.dumps(design()),raw=RAWS[i])
    for m in ARMS:
        values[f"hat{m}"]=h[m]
        values[f"fail{m}"]=f[m]
    np.savez(CACHE/f"run{i}.npz",**values)
    print("done",i,x.shape,"invalid",b.sum(),round(time.time()-t,1),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",type=int,default=3)
    args=ap.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    (OUT/"design.json").write_text(json.dumps(design(),indent=2)+"\n",encoding="utf-8")
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(generate_one,range(len(RAWS))))

if __name__=="__main__":
    main()
