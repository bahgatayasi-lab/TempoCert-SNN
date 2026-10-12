import unittest
from fractions import Fraction as F
import numpy as np
from tempocert_snn.events import EventStream
from tempocert_snn.models.lif import LIFLayer,SoftResetLIFClassifier
from tempocert_snn.bounds.polynomial_transport import polynomial_transport_bound,ordered_support,transport_profiles
from tempocert_snn.verification.rational import rational_exhaustive, rational_simulate
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule


def make_model(rng,beta=.9):
    return SoftResetLIFClassifier((LIFLayer(rng.uniform(-.4,1.3,(3,2)),rng.uniform(-.1,.15,3),beta,1.),),
                                 rng.uniform(-1,1,(3,3)),rng.uniform(-.2,.2,3))

class PolynomialTests(unittest.TestCase):
    def test_signed_support_against_legal_assignments(self):
        rng=np.random.default_rng(211)
        for times in ([0,1,3],[1,2],[0,3],[]):
            T=4;s=EventStream.from_pairs(T,1,[(0,t) for t in times])
            cost=rng.integers(-4,5,(5,T)).astype(float)
            lo,hi=ordered_support(times,T,2,cost,cost)
            values=np.stack([cost@apply_schedule(s,q,2)[:,0] for q in enumerate_legal_schedules(s,2)])
            self.assertTrue(np.all(lo<=values.min(0)))
            self.assertTrue(np.all(hi>=values.max(0)))
            np.testing.assert_allclose(lo,values.min(0),atol=1e-12)
            np.testing.assert_allclose(hi,values.max(0),atol=1e-12)
    def test_capacity_improves_independent_event_extrema(self):
        c=np.array([[1.,2.,3.,4.]])
        lo,hi=ordered_support([0,1,2],4,3,c,c)
        self.assertLess(hi[0],10.)
        self.assertGreaterEqual(hi[0],9.)
        self.assertLessEqual(lo[0],6.)
    def test_random_rational_enclosure(self):
        rng=np.random.default_rng(212)
        for i in range(24):
            model=make_model(rng,beta=[0.,.5,.9,1.][i%4])
            cells=rng.choice(10,i%5,replace=False)
            s=EventStream.from_pairs(5,2,[(int(c%2),int(c//2)) for c in cells])
            eps=i%3;y=i%3
            b=polynomial_transport_bound(model,s,eps,y)
            oracle=rational_exhaustive(model,s,eps,y)
            self.assertTrue(oracle['exhaustive'])
            self.assertEqual(b['status'],'complete')
            self.assertLessEqual(F(b['lower_margin']),oracle['minimum_margin'])
            self.assertTrue(all(a<=v for a,v in zip(b['count_lower'],oracle['count_lower'])))
            self.assertTrue(all(a>=v for a,v in zip(b['count_upper'],oracle['count_upper'])))
    def test_filtered_profiles_rational(self):
        s=EventStream.from_pairs(5,2,[(0,0),(0,1),(0,4),(1,3)])
        for beta in (0.,.9,1.):
            p=transport_profiles(s,2,beta)
            for q in enumerate_legal_schedules(s,2):
                x=apply_schedule(s,q,2)
                for t in range(5):
                    for line in range(2):
                        v=sum((F(beta)**(t-d)*int(x[d,line]) for d in range(t+1)),F(0))
                        self.assertLessEqual(F(p['filtered_lower'][t,line]),v)
                        self.assertGreaterEqual(F(p['filtered_upper'][t,line]),v)
    def test_threshold_equality_and_empty_stream(self):
        layer=LIFLayer(np.array([[.5,.5]]),np.zeros(1),1.,1.)
        m=SoftResetLIFClassifier((layer,),np.array([[1.],[-1.]]),np.zeros(2))
        for events in ([],[(0,0),(0,1)]):
            s=EventStream.from_pairs(4,2,events)
            b=polynomial_transport_bound(m,s,0,0)
            exact=rational_exhaustive(m,s,0,0)
            self.assertLessEqual(F(b['lower_margin']),exact['minimum_margin'])
            self.assertLessEqual(b['count_lower'][0],exact['count_lower'][0])
            self.assertGreaterEqual(b['count_upper'][0],exact['count_upper'][0])
    def test_beyond_old_event_cap_and_resource_refusal(self):
        m=make_model(np.random.default_rng(213))
        s=EventStream.from_pairs(24,2,[(i%2,i//2) for i in range(32)])
        b=polynomial_transport_bound(m,s,2,0)
        self.assertEqual(b['status'],'complete')
        self.assertLessEqual(b['peak_count_states'],2*(s.horizon+1))
        limited=polynomial_transport_bound(m,s,2,0,max_support_cells=1)
        self.assertEqual(limited['status'],'resource_limit')
        self.assertIsNone(limited['lower_margin'])
        self.assertFalse(limited['certified'])
    def test_exact_real_and_float64_threshold_semantics(self):
        theta=float(.1+.2)
        layer=LIFLayer(np.array([[.1,.2]]),np.zeros(1),1.,theta)
        m=SoftResetLIFClassifier((layer,),np.array([[1.],[-1.]]),np.zeros(2))
        s=EventStream.from_pairs(1,2,[(0,0),(1,0)])
        exact_counts,margin=rational_simulate(m,s.to_dense(),0)
        self.assertEqual(exact_counts,[0])
        self.assertEqual(m.simulate(s.to_dense()).spike_counts.tolist(),[1.])
        b=polynomial_transport_bound(m,s,0,0)
        self.assertLessEqual(F(b['lower_margin']),margin)
        self.assertFalse(b['certified'])

    def test_invalid_request_and_overflow(self):
        m=make_model(np.random.default_rng(214));s=EventStream.from_pairs(4,2,[])
        for eps in (-1,.5):
            with self.assertRaises(ValueError):polynomial_transport_bound(m,s,eps,0)
        with self.assertRaises(ValueError):polynomial_transport_bound(m,s,1,3)
        huge=SoftResetLIFClassifier((LIFLayer(np.full((1,2),1e308),np.array([1e308]),1.,1.),),np.ones((2,1)),np.zeros(2))
        b=polynomial_transport_bound(huge,s,1,0)
        self.assertEqual(b['status'],'numerical_failure');self.assertFalse(b['certified'])

if __name__=='__main__':unittest.main()
