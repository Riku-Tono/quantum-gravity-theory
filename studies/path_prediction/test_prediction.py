"""Check geometry, fixed forecasting, blind readout, numerical accuracy and controls."""
import unittest
import csv
from unittest.mock import patch

from model import *
from validate import check_lock
from physics import realspace_u
from scipy.optimize import brentq


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock=check_lock()
        cls.report=json.loads((OUT/'validation.json').read_text(encoding='utf-8'))
        cls.spline=make_map()

    def test_real_space(self):
        q=forecast(NOMINAL)
        for L,d in zip([A,B],q[:2]):
            self.assertAlmostEqual(brentq(lambda x:realspace_u(x,L),18,22),d,places=10)
        np.testing.assert_allclose(q[2:4],np.exp(-2*T*rates(np.array(DB),B)[0])
                                   *np.sinh(2*T*np.array([realspace_u(x,B) for x in DB])),atol=2e-13)

    def test_interpolation(self):
        xs=np.array([9.438,9.7325,9.99,10.005,10.113,10.345,10.7419])
        np.testing.assert_allclose(self.spline(xs),forecast(xs),rtol=0,atol=5e-9)

    def test_frozen_records(self):
        self.assertEqual(self.report['frozen_sha'],sha(OUT/'locked.json'))
        for i,(d,out) in enumerate(zip(self.lock['examples'],self.report['examples'])):
            na,ma,nb,mb=d['plan']
            a=observe(true_channels(A),na,ma,1,rng(1,i))
            s,f=train(a)
            np.testing.assert_allclose(f[0],d['prediction'],rtol=0,atol=1e-13)
            self.assertAlmostEqual(float(s[0]),d['sigma_A'],places=12)
            with patch('model.invert_scores',side_effect=AssertionError("Holdout refit")):
                b=observe(true_channels(B),nb,mb,1,rng(2,i))
                np.testing.assert_allclose(b['z'][0],out['Z_obs'],atol=1e-13,rtol=0)
                self.assertAlmostEqual(float(contrast(f,b['z'])[0]),out['C0'],places=12)
                self.assertAlmostEqual(float(secant(f,b['z'])[0]),out['distance_readout'],places=12)

    def test_null_translation(self):
        for sig in [9.9,10.,10.1]:
            f=forecast(sig)
            self.assertTrue(f[2]>0>f[3] and f[4]>0>f[5])
            for null in [False,True]:
                P,M,y,x=true_channels(B,sig,stationary=null)
                mu,h=score(y,x,P,M)
                z=np.exp(h)*mu
                np.testing.assert_allclose(z,f[4:] if null else f[2:4],atol=3e-14)
                if null:
                    self.assertAlmostEqual(contrast(f,2*z),0.,places=12)
                else:
                    self.assertGreater(contrast(f,z),0.)
                    self.assertAlmostEqual(secant(f,z),f[1],places=12)
        self.assertTrue(np.isnan(secant(f,np.array([.02,.01]))))

    def test_null_false_positive_independent_batches(self):
        with (OUT/'null_check.csv').open(encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),10)
        self.assertTrue(all(float(r['move_power'])<.055 for r in rows))
        self.assertTrue(all(int(r['rng_index'])>=1000 for r in rows))

    def test_coverage_and_allocation(self):
        with (OUT/'power.csv').open(encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),len(PLANS))
        for row,plan in zip(rows,PLANS):
            na,ma,nb,mb=plan
            self.assertEqual(int(row['total_main']),na+nb)
            self.assertEqual(int(row['cal_windows']),2*(ma+mb))
            self.assertGreater(np.min(np.linalg.eigvalsh(predictive_cov(plan))),0.)
            self.assertTrue(.94<float(row['compatibility'])<.96)
            self.assertLessEqual(float(row['all_three']),float(row['sign_and_move']))


if __name__=='__main__':
    unittest.main(verbosity=2)
