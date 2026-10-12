import sys,unittest,random
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multiclass_lp import make_context,envelope_margin,solve,select_competitor
from retiming_projection import project,training_candidates
from train_phase6b import dense_forward
from tempocert_snn.models.lif import LIFLayer,SoftResetLIFClassifier
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.events import EventStream
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule,is_legal_schedule
from tempocert_snn.verification.rational import rational_simulate

class CorrectiveTests(unittest.TestCase):
    def model(self,k=3):
        rng=np.random.default_rng(68001)
        m=SoftResetLIFClassifier((LIFLayer(rng.uniform(.1,1.2,(3,2)),rng.uniform(-.05,.05,3),.875,1.),),rng.normal(size=(k,3)),rng.normal(size=k))
        return m,TorchSoftResetLIFClassifier.from_numpy(m,dtype=torch.float64,device='cpu')
    def test_projection_against_exhaustive_matching(self):
        rng=np.random.default_rng(68003)
        for events in [[],[(0,0),(0,1),(1,3)],[(0,t) for t in range(4)]]:
            s=EventStream.from_pairs(4,2,events)
            for eps in [0,1,2]:
                for _ in range(3):
                    cost=rng.integers(-10,11,(4,2));q=project(s,cost,eps)
                    values=[float((apply_schedule(s,v,eps)*cost).sum()) for v in enumerate_legal_schedules(s,eps)]
                    self.assertEqual(float((apply_schedule(s,q,eps)*cost).sum()),max(values))
    def test_twenty_class_lp_relaxation_and_competitor(self):
        m,tm=self.model(20)
        for events in [[],[(0,0),(0,1),(1,3)]]:
            s=EventStream.from_pairs(4,2,events)
            for y,other in [(0,19),(19,2),(7,0)]:
                ctx=make_context(tm,s,1,.005);k,values=select_competitor(tm,ctx,y)
                self.assertEqual(set(values),set(range(20))-{y});self.assertEqual(k,min(values,key=values.get))
                value,_,_,_=envelope_margin(tm,ctx,y,other)
                exact=[]
                for q in enumerate_legal_schedules(s,1):
                    counts,_=rational_simulate(m,apply_schedule(s,q,1),y)
                    exact.append(sum(((F(float(a))-F(float(b)))*n for a,b,n in zip(m.readout_weight[y],m.readout_weight[other],counts)),F(float(m.readout_bias[y]))-F(float(m.readout_bias[other]))))
                self.assertLessEqual(float(value.detach()),float(min(exact))+1e-7)
    def test_fixed_context_lp_gradient_by_finite_difference(self):
        _,tm=self.model(3);s=EventStream.from_pairs(4,2,[(0,0),(0,1),(1,3)]);ctx=make_context(tm,s,1,.02)
        value,_,_,_=envelope_margin(tm,ctx,0,2);grads=torch.autograd.grad(value,tuple(tm.parameters()))
        params=dict(tm.named_parameters());gg=dict(zip(params,grads));h=1e-5
        for name,index in [('layers.0.weight',(0,0)),('layers.0.bias',(0,)),('readout_weight',(0,0)),('readout_bias',(0,))]:
            p=params[name];old=float(p[index].detach());vals=[]
            for sign in [-1,1]:
                with torch.no_grad():p[index]=old+sign*h
                vals.append(solve(tm,ctx,0,2)[0]['margin'])
            with torch.no_grad():p[index]=old
            fd=(vals[1]-vals[0])/(2*h)
            self.assertAlmostEqual(fd,float(gg[name][index]),delta=2e-4)
        self.assertGreater(sum(float(g.abs().sum()) for n,g in gg.items() if n.startswith('layers.')),0.)
    def test_training_attack_is_legal_and_retains_nominal_candidate(self):
        _,tm=self.model(20);ss=[EventStream.from_pairs(4,2,[(0,0),(0,1),(1,3)]),EventStream.from_pairs(4,2,[])];y=[0,19]
        adv,qs=training_candidates(tm,ss,y,1,68007)
        nominal=torch.tensor(np.stack([s.to_dense() for s in ss]),dtype=torch.float64)
        with torch.no_grad():
            old=torch.nn.functional.cross_entropy(dense_forward(tm,nominal)[0],torch.tensor(y),reduction='none')
            new=torch.nn.functional.cross_entropy(dense_forward(tm,adv)[0],torch.tensor(y),reduction='none')
        self.assertTrue(torch.all(new>=old-1e-12))
        for i,(s,q) in enumerate(zip(ss,qs)):
            self.assertTrue(is_legal_schedule(s,q,1));self.assertTrue(np.array_equal(adv[i].numpy(),apply_schedule(s,q,1)))
    def test_invalid_lp_competitor_and_trust_box(self):
        _,tm=self.model();s=EventStream.from_pairs(4,2,[]);ctx=make_context(tm,s,1,.005)
        with self.assertRaises(AssertionError):solve(tm,ctx,1,1)
        with torch.no_grad():tm.layers[0].bias[0]+=.1
        with self.assertRaises(AssertionError):solve(tm,ctx,0,2)
if __name__=='__main__':unittest.main()
