"""Tests use fabricated inputs only, never evidence for an experimental claim."""
from math import cos, exp, sin
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import binom, chi2

import calibrate as cal
import study as s


class Check(unittest.TestCase):
    def test_sharp_bound(self):
        for t in (0, .1, 4.36, 5, 15):
            for b in (0, .01, .03, .05):
                limit = cal.envelope(t,b)
                self.assertAlmostEqual(s.yx(t,b,b)[0],limit)
                for g in (0.,.01,.03,.08,.32):
                    for c in np.linspace(-g,min(g,b),51):
                        self.assertLessEqual(s.yx(t,g,c)[0],limit+1e-14)
                        self.assertLessEqual(c,4*t*(g+c)/(8*t)+1e-15 if t else g)

    def test_mimic_and_sign(self):
        y,x = s.dp(5)
        self.assertAlmostEqual(y,.2939568410180152,places=13)
        self.assertAlmostEqual(x,.2976353976353606,places=13)
        b = s.critical(5,y)
        self.assertAlmostEqual(s.yx(5,b,b)[0],y)
        self.assertLess(s.dp(5,c=-.03)[0],cal.envelope(5,.03))
        self.assertGreater(s.dp(5,c=0.)[0],cal.envelope(5,.03))
        for t in np.linspace(0,20,16):
            g,v = s.GAMMA + s.A, s.C0 + s.u(10)
            self.assertGreater(g,v)
            np.testing.assert_allclose(s.dp(t),s.yx(t,g,v),rtol=0,atol=1e-14)

    def test_calibration_and_false_positives(self):
        r = cal.upper_from_statistic("gaussian",.90,.0025)
        self.assertAlmostEqual(r["max_sample_variance_rad2"],1.005636734867192)
        # At the calibration boundary the chance of passing equals alpha_cal.
        p = chi2.cdf(999*r["max_sample_variance_rad2"]/(40*(.03-.0025)),999)
        self.assertAlmostEqual(p,.025)
        self.assertEqual(cal.decide(r,1393)["decision"],"inconclusive_signal")
        self.assertEqual(cal.decide(r,1394)["decision"],"exceeds_calibrated_null")
        bad = cal.upper_from_statistic("gaussian",1.1,.0025)
        self.assertEqual(cal.decide(bad,2200)["decision"],"inconclusive_calibration")
        self.assertEqual(cal.decide(r)["decision"],"await_signal")
        k = cal.cutoff(2200,r["target_YY"],.025)
        self.assertEqual(k,1394)
        self.assertLess(binom.sf(k-1,2200,(1+r["target_YY"])/2)+p,.05)
        self.assertGreater(binom.sf(k-2,2200,(1+r["target_YY"])/2),.025)
        self.assertEqual(s.exact_plan(r["target_YY"],s.dp(5)[0])["n"],1714)

    def test_non_gaussian_bound(self):
        for a in np.linspace(-6,6,26):
            for b in np.linspace(-6,6,26):
                self.assertLessEqual(sin(a)*sin(b), (1-cos(a+b))/2+1e-14)
        r = cal.upper_from_statistic("bounded",.20,.01)
        self.assertTrue(r["calibration_pass"])
        self.assertFalse(cal.upper_from_statistic("bounded",.21,.01)["calibration_pass"])

    def test_file_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"test.csv"
            header = "phi_A_rad,phi_B_rad\n"
            p.write_text(header+"0,0\n"*1000,encoding="utf-8-sig")
            self.assertEqual(cal.read_calibration(p,"gaussian"),0.)
            with self.assertRaises(ValueError):
                cal.read_calibration(p,"bounded")
            p.write_text(header+"1,0\n"*10000,encoding="utf-8")
            self.assertAlmostEqual(cal.read_calibration(p,"bounded"),sin(.5)**2)
            p.write_text(header+"0,NaN\n"*1000,encoding="utf-8")
            with self.assertRaises(ValueError):
                cal.read_calibration(p,"gaussian")
        with self.assertRaises(ValueError):
            cal.upper_from_statistic("bounded",.2,-.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
