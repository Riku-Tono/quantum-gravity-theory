"""Check identities and saved outputs. No Monte Carlo scratch files required."""
from pathlib import Path
import csv
import json
import unittest
import numpy as np
from scipy.stats import binom
import experiment as x
import precision as cal
from draws import FAMILY,N,EDGES,ARMS,CHECK_M
from analyze import bridge

def table(name):
    with (x.OUT/(name+".csv")).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))

class TestCalibration(unittest.TestCase):
    def test_reference_formula(self):
        p,m=x.hardware(x.SITE,np.zeros(4))
        self.assertAlmostEqual(p,.08533950,7)
        self.assertAlmostEqual(m,.05597377,7)
        for c in x.RAWS:
            w=cal.terms(p,m,c)
            self.assertAlmostEqual(w.sum(),c)
            self.assertAlmostEqual(cal.sd_stationary(p,m,c,100,10)**2,2*w.dot(w)/900)
        # In particular the blank's two terms are not optional.
        self.assertAlmostEqual(cal.error_cdf(0.,p,m,0.,100,10),.5,10)

    def test_raw_phase_covariance(self):
        # Known sample covariances, and varying per-cycle means.
        a=np.array([[[1.,1.],[-1.,-1.]],[[2.,2.],[0.,0.]]])
        b=np.zeros_like(a)
        self.assertAlmostEqual(cal.from_records(a,b),.20)
        self.assertAlmostEqual(cal.from_records(b,a),-.20)
        with self.assertRaises(ValueError):
            cal.from_records(a,a[:,:1])

    def test_sizing_and_inversion(self):
        p,m=x.hardware(x.SITE,np.zeros(4))
        c=x.RAWS[-1]
        r=cal.sizing(-.00015,.00053,p,m,c)
        self.assertEqual(r["per_arm_cycle"],130)
        self.assertLess(r["at_previous"],.95)
        self.assertGreater(r["at_m"],.95)
        for q in [-.00053,.00015]:
            f=cal.error_cdf(q,p,m,c,100,130)
            self.assertAlmostEqual(f,cal.error_cdf(q,p,m,c,100,130,24.),10)
        with self.assertRaises(ValueError):
            cal.sizing(-.0001,.00053,p,m,c,reserve=.0001)

    def test_timing(self):
        self.assertEqual(x.K,100)
        self.assertEqual(x.d.PLANS[x.PLAN.plan],(2500000,50000,4500000,100000))
        self.assertEqual(x.CUT,.0018604376869568234)
        self.assertAlmostEqual(x.end_times(0)["days"],423.287037037037)
        for m in ARMS:
            a=x.end_times(m)
            self.assertEqual(a["all_cal"],300000+200*m)
            self.assertAlmostEqual(24*(a["days"]-x.end_times(0)["days"]),a["extra_h"])
        self.assertAlmostEqual(x.SCALE,(7.75/5.5)**2)

    def test_noise_channels(self):
        for i in range(4):
            L,ds=list(x.d.s.POINTS.values())[i//2]
            levels=np.array([.06,-.09,.08,.05])
            hw=x.d.s.BASE.scaled(**dict(zip(["vib","jitter","white","floor"],1+levels)))
            p,m=x.d.s.pm(ds,L,hw)
            np.testing.assert_allclose(x.hardware(i,levels),[p[i%2],m[i%2]],rtol=5e-14)

    def test_signal_separation(self):
        # A calibration activates a distinct random stream after B acquisition.
        a,b,h,f=x.generate(41,.00075,182,arms=(9,),which=(1,))
        other,b2,h2,f2=x.generate(41,.00075,182,arms=(8,9),which=(1,))
        np.testing.assert_array_equal(a,other)
        np.testing.assert_array_equal(b,b2)
        np.testing.assert_array_equal(h[9],h2[9])
        self.assertFalse(f[9].any())

    def test_correction(self):
        for j,sigma in enumerate(x.SIGMAS):
            # Independent auxiliary correction must remove the mean shift exactly.
            a=x.FACTORS[j]
            base=np.vstack((a[:,:2],a[2:,2:]))/2
            intrinsic=base[:,0]-base[:,1]
            prediction=x.d.pp.forecast(sigma)
            self.assertAlmostEqual(x.d.pp.contrast(prediction,intrinsic[4:]),0,12)
            self.assertGreater(x.d.pp.contrast(prediction,intrinsic[2:4]),x.CUT)
            for raw in x.RAWS:
                signs=np.array([1.,-1.])
                measured=base*np.exp(raw*x.LAM[:,None]*signs)
                np.testing.assert_allclose(x.scores(measured,raw),intrinsic,atol=2e-15)
                for delta in EDGES:
                    observed=x.scores(measured,raw-delta)
                    expected=x.d.s.z_corrected(5.5,(18.5,21.),-2*x.T*delta,2*x.T*delta,sigma)
                    np.testing.assert_allclose(observed[:2],expected,atol=1e-15)

    def test_monitor_distribution(self):
        p,m=x.hardware(x.SITE,np.zeros(4))
        rng=np.random.default_rng(7395)
        n=4000
        # Integrated stochastic readout and analytic stationary count should agree closely.
        end=.03*np.sqrt(x.LAYOUT[0]["cycle_h"]/24)*rng.standard_normal((4,n,x.K))
        vals,bad=x.monitor(end,.00075,9,rng)
        sd=cal.sd_stationary(p,m,.00075,x.K,9)
        self.assertLess(abs(vals.mean()-.00075),5*sd/np.sqrt(n))
        self.assertLess(abs(vals.std()/sd-1),.06)
        self.assertFalse(bad.any())

    def test_original_movement_limit(self):
        # Same observable as drift.readout before any additional subtraction.
        seed=954
        rng=np.random.default_rng(seed)
        p,m=np.full((32,100),1.05),np.full((32,100),1.08)
        lo=np.full_like(p,.4)
        hi=np.full_like(p,.3)
        orig=x.d.readout(lo,hi,p,m,101,11,rng)
        r=np.random.default_rng(seed)
        y=2/101*r.binomial(101,.5+.25*(lo-hi))-1
        z=2/11*r.binomial(11,.5+.25*(lo+hi))-1
        np.testing.assert_allclose(orig,(.5*m*(z+y)).mean(1)-(.5*p*(z-y)).mean(1),atol=1e-15)

    @unittest.skipUnless((x.OUT/"summary.json").exists(),"run analyze.py first")
    def test_results(self):
        fixed=table("fixed")
        derived=[r for r in table("random") if r["confirmed"]=="True"]
        self.assertEqual(len(fixed)+len(derived),FAMILY)
        for r in fixed+derived:
            n=int(r["n"])
            self.assertEqual(n,N[x.RAWS.index(float(r["raw"]))])
            for k in ("fp","power","accuracy"):
                a=int(r[k+"_count"])
                b=float(r[k+"_bound"])
                self.assertAlmostEqual(a/n,float(r[k]))
                val=binom.cdf(a,n,b) if k=="fp" else binom.sf(a-1,n,b)
                self.assertAlmostEqual(val,.05/(3*FAMILY),9)
            self.assertLessEqual(int(r["both_count"]),min(int(r["accuracy_count"]),int(r["power_count"])))
        self.assertEqual(len(table("edges")),18)
        self.assertEqual(len(table("coverage")),54)
        summary=json.loads((x.OUT/"summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["family"],FAMILY)
        self.assertGreater(summary["approx_upper"],.0005)

    @unittest.skipUnless((x.OUT/"reference_check.csv").exists(),"run refine.py first")
    def test_refinements(self):
        fine=table("reference_check")
        for row in fine:
            k,n=int(row["k"]),int(row["n"])
            self.assertAlmostEqual(binom.sf(k-1,n,float(row["lower"])),.05/(2*len(fine)),9)
            self.assertAlmostEqual(binom.cdf(k,n,float(row["upper"])),.05/(2*len(fine)),9)
        grid=table("grid_check")
        self.assertEqual(len(grid),75)
        ok=[float(r["residual"]) for r in grid if r["passed"]=="True"]
        self.assertEqual((min(ok),max(ok)),(-.00015,.000545))
        self.assertTrue(all(float(r["residual"]) in ok for r in grid if min(ok)<=float(r["residual"])<=max(ok)))

if __name__=="__main__":
    unittest.main(verbosity=2)
