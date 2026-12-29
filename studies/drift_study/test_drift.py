"""Local cross-checks. Run after run.py for the two output checks."""
from dataclasses import replace
import csv
import unittest
import json
import numpy as np
from scipy.stats import binom
from drift import (Case, CUTS, PLANS, OUT, SITES, DAY, ph, pp, s, est, timing, timeline,
                   equipment, intrinsic, split_counts, simulate, limits, cal_log, draw_walk)

X=Case()

class Checks(unittest.TestCase):
    def test_windows(self):
        for plan,(a,ma,b,mb) in PLANS.items():
            x=Case(plan=plan)
            m=np.array([ma,ma,mb,mb])
            total=np.array([a,a,b,b])//2
            ny,nx=split_counts(x)
            np.testing.assert_array_equal(x.cycles*(ny+nx),total)
            self.assertTrue((nx>0).all())
            for order in ["bracket","front","local"]:
                y=replace(x,order=order)
                meta,rows,*_=timing(y)
                cal=[sum(r["windows"] for r in rows if r["site"]==site and r["role"]=="cal") for site in SITES]
                np.testing.assert_array_equal(y.cycles*np.array(cal),m)
                self.assertAlmostEqual(meta["days"]*DAY,
                    ph.T*(a+b+2*(ma+mb))+y.cycles*len(rows)*y.overhead,places=6)
                self.assertAlmostEqual(meta["AL_BL_h"]+meta["BL_next_AL_h"],meta["cycle_h"])
        with self.assertRaises(ValueError):
            timeline(Case(cycles=99))

    def test_independent_covariance(self):
        # Integrate the product of cumulative signed exposure functions, not min(t,u).
        for name in ["bracket","front","local"]:
            _,rows,_,_,_,_,V=timing(Case(order=name))
            g=np.zeros(4)
            W=np.zeros((4,4))
            prev=0.
            for r in rows:
                W+=(r["start_s"]-prev)*np.outer(g,g)
                f=g.copy()
                f[r["i"]]+=(-1 if r["role"]=="main" else (.5 if name=="bracket" else 1))
                W+=(r["end_s"]-r["start_s"])*(2*np.outer(g,g)+2*np.outer(f,f)+np.outer(f,g)+np.outer(g,f))/6
                prev=r["end_s"]
                g=f
            np.testing.assert_allclose(W/DAY,V,atol=2e-15)
            np.testing.assert_allclose(g,0)

    def test_time_order(self):
        x=replace(X,overhead=0)
        local=timing(replace(x,order="local"))[-1]
        br=timing(x)
        np.testing.assert_allclose(local/4,br[-1],atol=2e-15)
        self.assertLess(br[0]["centroid_lag_h"],1.e-10)
        self.assertGreater(br[0]["max_ref_gap_h"],14)
        front=timing(replace(x,order="front"))[-1]
        G=np.array([[41/3,17,15.5,13.5],[17,113/3,40.5,38.5],
                    [15.5,40.5,208/3,76],[13.5,38.5,76,352/3]])
        np.testing.assert_allclose(front,G*(40000*5/DAY/x.cycles))

    def test_carry(self):
        x=Case(carry=.8)
        _,_,chol,mid,*_=timing(x)
        rng=np.random.default_rng(332)
        actual=draw_walk(x,rng,3,chol,mid)
        r=np.random.default_rng(332)
        original=(x.q*chol)@r.standard_normal((4,len(chol),3*x.cycles))
        level=np.zeros((4,3))
        for k in range(x.cycles):
            ix=slice(k,None,x.cycles)
            np.testing.assert_allclose(actual[:,:,ix],original[:,:-1,ix]+level[:,None,:],atol=1.e-15)
            level=x.carry*(level+original[:,-1,ix])

    def test_hardware(self):
        for dv,dj,dw,df in [(0.,0.,0.,0.),(.07,-.05,.11,.02)]:
            hw=s.BASE.scaled(vib=1+dv,jitter=1+dj,white=1+dw,floor=1+df)
            fg,v,fd,j,w,_,_,vj=equipment().T
            p=fg*(1+df)+(v+vj*((1+dj)**2-1))*(1+dv)**2
            m=fd*(1+df)+j*(1+dj)**2+w*(1+dw)**2
            for i,(L,d) in enumerate(s.POINTS.values()):
                sl=slice(2*i,2*i+2)
                np.testing.assert_allclose([p[sl],m[sl]],s.pm(d,L,hw),rtol=3e-14)

    def test_frozen_template(self):
        self.assertEqual(CUTS[PLANS["base"]],.0018604376869568234)
        for sigma in [9.9,10.,10.1]:
            f=pp.forecast(sigma)
            l,h,l0,h0=intrinsic(sigma).T
            a,b=(l-h)[:2]/2,(l-h)[2:]/2
            self.assertAlmostEqual(est.invert_scores(a),sigma,places=5)
            np.testing.assert_allclose(f[2:4],b,atol=1e-13)
            self.assertAlmostEqual(pp.contrast(f,(l0-h0)[2:]/2),0,places=12)
            self.assertGreater(pp.contrast(f,b),X.threshold)
            self.assertLess(abs(ph.rates(f[1],pp.B,sigma)[1]),1.e-14)
            self.assertAlmostEqual(f[0]+(ph.node(pp.B,sigma)-ph.node(pp.A,sigma)),f[1])

    def test_calibration_correction(self):
        rng=np.random.default_rng(2216)
        v=.53
        vals=np.full(200000,v)
        mean_exp=np.exp(sum(cal_log(vals,399,.5,rng) for _ in range(2)))
        self.assertLess(abs(mean_exp.mean()-np.exp(v)),5*mean_exp.std()/np.sqrt(len(vals)))

    def test_replay(self):
        a=simulate(Case(cycles=20),320,7762)
        b=simulate(Case(cycles=20),320,7762)
        self.assertEqual(a,b)
        self.assertLessEqual(a["both_count"],min(a["accuracy_count"],a["power_count"]))

    def test_bounds(self):
        for k in [0,1,320,1000]:
            l,u=limits(k,1000,.05/18)
            if k>0:
                self.assertAlmostEqual(binom.sf(k-1,1000,l),.05/18)
            if k<1000:
                self.assertAlmostEqual(binom.cdf(k,1000,u),.05/18)

    @unittest.skipUnless((OUT/"summary.json").is_file(),"run confirm first")
    def test_summary(self):
        summary=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
        design=json.loads((OUT/"confirm_design.json").read_text(encoding="utf-8"))
        self.assertEqual(len(design)*3,summary["claims"])
        for plan in design:
            r=summary["results"][plan["label"]]
            self.assertEqual(r["threshold"],X.threshold)
            self.assertEqual(r["reps"],plan["reps"])
            for name in ["fp","power","accuracy"]:
                k,n=r[name+"_count"],r["reps"]
                self.assertAlmostEqual(k/n,r[name])
                b=r[name+"_bound"]
                p=binom.cdf(k,n,b) if name=="fp" else binom.sf(k-1,n,b)
                self.assertAlmostEqual(p,.05/summary["claims"])
            self.assertEqual(r["passed"],r["fp_bound"]<=.05 and r["power_bound"]>=.90 and r["accuracy_bound"]>=.95)

    @unittest.skipUnless((OUT/"scan.csv").is_file(),"run scan first")
    def test_tables(self):
        seeds=set()
        stages=["confirm","scan"]
        if (OUT/"challenge.csv").is_file():
            stages.append("challenge")
        for stage in stages:
            design=json.loads((OUT/(stage+"_design.json")).read_text(encoding="utf-8"))
            with (OUT/(stage+".csv")).open(encoding="utf-8") as fp:
                rows=list(csv.DictReader(fp))
            self.assertEqual(len(design),len(rows))
            for plan,r in zip(design,rows):
                self.assertEqual(plan["label"],r["label"])
                self.assertNotIn(int(r["seed"]),seeds)
                seeds.add(int(r["seed"]))
                self.assertLessEqual(int(r["both_count"]),int(r["power_count"]))
                self.assertEqual(float(r["threshold"]),X.threshold)

if __name__=="__main__":
    unittest.main(verbosity=2)
