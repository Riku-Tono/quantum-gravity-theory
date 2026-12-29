"""Regression and independent model checks. No experimental data."""
import unittest
import numpy as np
from scipy.special import erf
from scipy.optimize import brentq
from physics import (R,K,T,node,rates,realspace_u,realspace_kernel,environment,
                     kernel,moments,score,invert_node)
from estimate import invert_scores,simulate,joint_sign_rejection


class Geometry(unittest.TestCase):
    def test_point_kernel(self):
        x=np.linspace(.001,50.,199)
        np.testing.assert_allclose(kernel(x,10,0),erf(x/20)/x,atol=3e-15,rtol=0)
        # With no exchange and zero radius the f'' root is different from the finite-L root.
        self.assertAlmostEqual(node(10,10,0,0),20.036777333147,10)

    def test_independent_real_space(self):
        d=np.array([0,1,10,20,35])
        for r in [R,.5,2.,4.]:
            np.testing.assert_allclose(kernel(d,10.,r),realspace_kernel(d,10.,r),rtol=1e-12)
        for l in [5.5,7.75,10]:
            d0=brentq(lambda d:realspace_u(d,l),17.,23.)
            self.assertAlmostEqual(d0,node(l),10)
            self.assertAlmostEqual(invert_node(d0,l),10.,10)

    def test_transverse_and_longitudinal(self):
        d=np.arange(15.,40.,.05)
        for l in (5.5,7.75,10):
            self.assertTrue((rates(d,l,transverse=True)[1]>0).all())
            u=rates(d,l)[1]
            self.assertEqual(np.count_nonzero(np.diff(np.sign(u))),1)
            self.assertTrue(u[0]>0>u[-1])
        self.assertRaises(ValueError,rates,11,10)

    def test_environment(self):
        d=node(10)
        v=environment(d,10)
        self.assertAlmostEqual(v["cp_position"],.025307256958,9)
        self.assertAlmostEqual(v["cp_jitter"],.053932924315,9)
        self.assertAlmostEqual(v["bias"],15.852060033657,8)
        grid=np.arange(15.,30.001,.05)
        self.assertTrue((moments(grid,10)["v"]<0).all())
        self.assertEqual(np.count_nonzero(np.diff(np.sign(moments(grid,5.5)["v"]))),2)


class Inference(unittest.TestCase):
    def test_correction(self):
        d=np.linspace(18.,22.,51)
        for l in [5.5,7.75,10.]:
            z=moments(d,l)
            a,b=score(z["YY"],z["XX"],z["P"],z["M"])
            stable=b<5
            np.testing.assert_allclose((np.exp(b)*a)[stable],z["corrected"][stable],atol=2e-13)
            self.assertTrue(np.all(np.abs(a)<=1.))

    def test_inverse(self):
        for l,ds in [(5.5,(18.5,21.)),(7.75,(18.75,21.))]:
            for s in (9.5,9.9,10.,10.5):
                z=moments(ds,l,s)
                self.assertAlmostEqual(float(invert_scores(z["corrected"],l,ds)),s,6)
        self.assertTrue(np.isnan(invert_scores([1.,1.])))
        self.assertTrue(np.isnan(invert_scores([-1.,1.])))

    def test_null_and_reproducibility(self):
        # Null at both endpoints: calibrated experiment with dephasing but no DP.
        rng=np.random.default_rng(4019)
        n,cal=50000,5000
        P,M=environment([18.5,21.],5.5)["P"],environment([18.5,21.],5.5)["M"]
        ph,mh=rng.chisquare(cal-1,(2,30000,2))/(cal-1)*np.stack([P,M])[:,None,:]
        yy=(np.exp(-M)-np.exp(-P))/2
        mu,_=score(yy,yy+np.exp(-P),ph,mh)
        k=rng.binomial(n,(1+mu)/2)
        # Force the other endpoint to pass, so this tests each null separately.
        for i in [0,1]:
            v=k.copy()
            v[:,1-i]=n*i
            self.assertLess(joint_sign_rejection(v,n,ph,mh,cal).mean(),.05)
        a=simulate(5.5,25000,reps=5000,seed=13)
        self.assertEqual(a,simulate(5.5,25000,reps=5000,seed=13))
        self.assertGreater(a["p_abs_050"],.94)
        self.assertLess(a["p_abs_050"],a["bracket"])


if __name__=="__main__":
    unittest.main(verbosity=2)
