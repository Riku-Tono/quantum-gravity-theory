"""Sensitivity check only. Never changes the saved models or rejection thresholds."""
from validate import check_lock,save
from model import *
import csv

TRIALS=80000
DRIFT=.00018


def run():
    check_lock()
    table=make_map()
    with (OUT/'thresholds.csv').open(encoding='utf-8') as f:
        data=list(csv.DictReader(f))
    scans=[]
    for i in (7,12,13):
        na,ma,nb,mb=PLANS[i]
        threshold=float(data[i]['critical'])
        if int(data[i]['NB'])!=nb or int(data[i]['NA'])!=na:
            raise ValueError("threshold plan mismatch")
        for j,(drift_a,drift_b) in enumerate([(0,0),(0,1),(0,-1),(1,1),(-1,-1),(-1,1),(1,-1)]):
            # Same additive offset at the two distances within a given geometry.
            shifts=np.array([drift_a,drift_b])*DRIFT
            a=observe(true_channels(A,dc=shifts[0]),na,ma,TRIALS,rng(40,i,j))
            s,f=train(a,table)
            out=dict(NA=na,NB=nb,dc_A=shifts[0],dc_B=shifts[1],reps=TRIALS,
                     cut=threshold,mean_pred=f[:,1].mean())
            for k,null in enumerate([True,False]):
                b=observe(true_channels(B,stationary=null,dc=shifts[1]),nb,mb,
                          TRIALS,rng(41,i,j,k))
                detect=contrast(f,b['z'])>threshold
                out['false_positive' if null else 'move_power']=detect.mean()
            scans.append(out)
    save('drift.csv',scans)
    check_lock()


if __name__=='__main__':
    run()
