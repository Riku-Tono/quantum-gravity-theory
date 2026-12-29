"""Checks for the added discrimination experiments. Run from this directory."""
import csv
import json
import unittest

import numpy as np
from scipy.stats import binom
from scipy.special import roots_legendre

import adaptive as ad
import independent as ind
import mimic
import refit
import spatial as sp
import width_bound as wb


def read(name):
    return json.loads((sp.OUT/name).read_text(encoding='utf-8'))


def rows(name):
    with (sp.OUT/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


class Tests(unittest.TestCase):
    def test_two_implementations(self):
        # Spatial convolution vs the radial Fourier integral, finite exchanges.
        d=wb.D
        dp,fn=refit.response(d,448,32)
        np.testing.assert_allclose(dp,np.r_[*sp.rates(d,5.5,n=16)],atol=2e-12,rtol=0)
        np.testing.assert_allclose(fn(np.log(mimic.BASE))[0],mimic.mix(mimic.BASE,d),
                                   atol=2e-12,rtol=0)

    def test_physical_guards(self):
        with self.assertRaises(ValueError):
            sp.rates(6.,5.5)
        with self.assertRaises(ValueError):
            sp.environment(22.,7.75,.2)
        with self.assertRaises(ValueError):
            sp.yy(.1,.2,0.,0.,5.)

    def test_widths(self):
        np.testing.assert_allclose(ind.WIDTH,[10*(5-np.sqrt(15)),20,10*(5+np.sqrt(15))])
        np.testing.assert_allclose(ind.AMP/ind.AMP.sum(),np.array([5,8,5])/18)
        self.assertAlmostEqual(sum(abs(ind.W)),1.)
        self.assertAlmostEqual(sum(ind.W),0.)

    def test_independent_scores(self):
        ref=read('independent.json')
        for key,j in [('DP',1),('G3',-1)]:
            group=ref[key]
            for vec in (group['YY'],group['worst_found']['YY']):
                self.assertGreater(j*(ind.W@vec-ind.CUT),.0017)
                self.assertLess(vec[1],-.015)
            y=ind.means(j,np.array(group['worst_found']['x']),n=24)
            np.testing.assert_allclose(y,group['worst_found']['YY'],atol=1e-10,rtol=0)

    def test_discrete_tails(self):
        n=ind.N
        k,l=ind.limits(n)
        self.assertEqual((k,l),(2953679,2958481))
        p=(1+ind.CUT)/2
        self.assertLessEqual(binom.cdf(k,n,p),.025)
        self.assertLessEqual(binom.sf(l-1,n,p),.025)
        self.assertGreater(binom.cdf(k+1,n,p),.025)
        self.assertGreater(binom.sf(l-2,n,p),.025)
        a=[r for r in rows('independent_budget.csv') if int(r['N'])==n]
        self.assertGreater(float(a[2]['correct_lower']),.95)

    def test_mimics(self):
        ref=read('mimic.json')
        for key in ['base','independent']:
            r=ref[key]
            pars=np.r_[r['widths'],r['amplitudes']]
            self.assertTrue(np.all(pars>0))
            self.assertGreater(max(abs(pars/mimic.BASE-1)),.1)
            delta=mimic.mix(pars,r['D'],r['L'],r['T'],24)-np.r_[*sp.rates(r['D'],r['L'],r['T'],n=24)]
            self.assertLess(max(abs(delta)),1e-11)
        six=ref['six']
        self.assertGreater(six['rms'],wb.RHO)
        self.assertLess(six['rms'],.00116)
        np.testing.assert_allclose(six['DP'],read('width_bound.json')['raw_DP'],rtol=0,atol=1e-11)
        np.testing.assert_array_equal(wb.P,mimic.P)
        np.testing.assert_array_equal(wb.D,mimic.D)

    def test_inverse(self):
        for k in [0,3,5]:
            r=np.r_[*sp.rates(wb.D,wb.L,components=k,n=16)]
            np.testing.assert_allclose(wb.inverse(wb.raw(r)),r,atol=1e-13,rtol=0)
            e=1e-6
            fd=np.array([(wb.raw(r+v)-wb.raw(r-v))/(2*e) for v in np.eye(7)*e]).T
            np.testing.assert_allclose(fd,wb.jacobian(r),atol=1e-9,rtol=0)

    def test_calibrated_mixture(self):
        # Enumerate the actual binary basis choice, including the output sign.
        for k in [0,3]:
            r=np.r_[*sp.rates(wb.D,wb.L,components=k,n=16)]
            g,b=sp.environment(wb.D,wb.L)
            for dc in [-ad.BAND,0.,ad.BAND]:
                xy=mimic.all_means(r,wb.D,wb.L,wb.T,sp.VIB5,dc)
                x,y=xy[:6],xy[6:]
                for h in [-ad.BAND,-.0001,0.,.0001,ad.BAND]:
                    p=(1+np.exp(-4*wb.T*abs(h)))/2
                    expected=p*np.r_[x[-1],y]-(1-p)*np.sign(h)*np.r_[y[-1],x]
                    obs=ad.adjusted(r,dc,np.array([[h]]))[0]
                    np.testing.assert_allclose(obs,expected,atol=2e-12,rtol=0)
                    gap=obs/np.exp(-ad.TWO_T*abs(h))-wb.raw(r)
                    self.assertLessEqual(max(abs(gap)),ad.TWO_T*abs(dc-h)+1e-13)

    def test_boxes_and_adaptive(self):
        f=read('width_bound.json')
        self.assertGreater(f['separation']['smallest_ratio'],wb.RHO)
        self.assertLess(max(f['grid']['error_terms'].values())+f['grid']['max_ratio_change_12_to_16'],
                        f['grid']['allowance'])
        r=read('adaptive.json')
        self.assertEqual(len(r['checks']),len(ad.SIGMA))
        self.assertTrue(all(v['smallest_ratio']>v['rho']==ad.RHO for v in r['checks']))
        sample=rows('adaptive.csv')
        dp=[s for s in sample if s['case']=='DP' and float(s['sensor_bias'])==0.]
        self.assertEqual(len(dp),36)
        self.assertGreater(min(float(s['lower']) for s in dp),.95)

    def test_accounting(self):
        for fname,cols in [('confirmation.csv',['wrong','correct']),('independent_mc.csv',['DP','G3']),
                           ('adaptive.csv',['reject_G3']),('refitted_mc.csv',['reject_G3']),
                           ('drift.csv',['wrong','correct'])]:
            for r in rows(fname):
                self.assertEqual(sum(int(r[k]) for k in cols+['undecided']),int(r['reps']))
        for r in read('width_bound.json')['trials']:
            self.assertLessEqual(r['simultaneous_95'][0],r['rejects']/wb.REPS)
            self.assertGreaterEqual(r['simultaneous_95'][1],r['rejects']/wb.REPS)


if __name__=='__main__':
    unittest.main(verbosity=2)
