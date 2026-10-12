import sys,unittest
from pathlib import Path
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase6b_oracles import MulticlassDyadicOracle,MulticlassLinearOracle
from phase6b_common import preprocess,split_indices,read,ROOT
from phase6a_methods import bound
from tempocert_snn.models.lif import LIFLayer,SoftResetLIFClassifier
from tempocert_snn.events import EventStream
from tempocert_snn.verification.rational import rational_simulate,rational_exhaustive
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule

class Phase6BTests(unittest.TestCase):
    def test_multiclass_integer_oracle_against_fraction(self):
        rng=np.random.default_rng(65001)
        for k in [2,3,5,20]:
            for beta in [0.,.5,.875,.9,1.]:
                m=SoftResetLIFClassifier((LIFLayer(rng.uniform(-.3,1.4,(4,2)),rng.uniform(-.1,.2,4),beta,1.),),rng.normal(size=(k,4)),rng.normal(size=k))
                o=MulticlassDyadicOracle(m)
                for x in [np.zeros((5,2)),rng.integers(0,2,(5,2)),np.ones((5,2))]:
                    for y in range(k):
                        a=o.simulate(x,y);counts,margin=rational_simulate(m,x,y)
                        self.assertEqual(a['counts'],counts);self.assertEqual(F(a['margin']),margin)
                        logits=[sum((F(float(w))*n for w,n in zip(row,counts)),F(float(b))) for row,b in zip(m.readout_weight,m.readout_bias)]
                        self.assertEqual(a['prediction'],max(range(k),key=lambda j:logits[j]))
    def test_ties_thresholds_and_invalid_inputs(self):
        m=SoftResetLIFClassifier((LIFLayer(np.array([[.1,.2]]),np.zeros(1),1.,float(.1+.2)),),np.zeros((20,1)),np.zeros(20))
        o=MulticlassDyadicOracle(m);r=o.simulate(np.ones((1,2)),19)
        self.assertEqual(r,dict(counts=[0],prediction=0,margin='0'))
        for x,y in [(np.full((1,2),2),0),(np.ones((1,2)),20),(np.zeros((0,2)),0)]:
            with self.assertRaises(ValueError):o.simulate(x,y)
    def test_linear_multiclass_exact_matching(self):
        rng=np.random.default_rng(65003)
        for k in [3,20]:
            for block in [1,2,4]:
                state=dict(horizon=4,lines=2,block=block,weight=rng.normal(size=(k,8//block)).tolist(),bias=rng.normal(size=k).tolist())
                o=MulticlassLinearOracle(state)
                for events in [[],[(0,0),(0,1),(1,3)],[(0,t) for t in range(4)]]:
                    s=EventStream.from_pairs(4,2,events)
                    for eps in [0,1,2]:
                        for y in [0,k-1]:
                            values=[]
                            for q in enumerate_legal_schedules(s,eps):
                                x=apply_schedule(s,q,eps);r=o.simulate(x,y)
                                counts=x.reshape(4//block,block,2).sum(1).ravel()
                                logits=[sum((F(float(w))*int(n) for w,n in zip(row,counts)),F(float(b))) for row,b in zip(state['weight'],state['bias'])]
                                v=min(logits[y]-z for j,z in enumerate(logits) if j!=y)
                                self.assertEqual(F(r['margin']),v);values.append(v)
                            self.assertEqual(o.minimum(s,eps,y),min(values))
    def test_twenty_class_bound_enclosures(self):
        rng=np.random.default_rng(65009)
        m=SoftResetLIFClassifier((LIFLayer(rng.normal(size=(3,2)),np.zeros(3),.875,1.),),rng.normal(size=(20,3)),rng.normal(size=20))
        s=EventStream.from_pairs(4,2,[(0,0),(0,1),(1,3)]);c=read(ROOT/'configs/phase6b.json')
        for y in [0,7,19]:
            for eps in [0,1,2]:
                exact=rational_exhaustive(m,s,eps,y);self.assertTrue(exact['exhaustive'])
                for method in c['methods'][:3]:
                    result=bound(method,m,s,eps,y,c)
                    self.assertEqual(result['status'],'complete')
                    self.assertLessEqual(F(result['exact_box_margin']),exact['minimum_margin'])
    def test_preprocessing_preserves_variable_occupancy(self):
        c=dict(units=700,lines=2,horizon=32,window_seconds=1.4)
        times=np.arange(24)*1.4/32+0.001
        s,stats=preprocess(times,np.zeros(24),c)
        self.assertEqual(len(s.events),24) # Beyond the former fixed 16-event cap.
        s,stats=preprocess([0,0,1.4,-.1],[0,1,699,699],c)
        self.assertEqual(len(s.events),1);self.assertEqual(stats['merged_same_band_bin'],1);self.assertEqual(stats['outside_window'],2)
        self.assertEqual(len(preprocess([],[],c)[0].events),0)
        for t,u in [([float('nan')],[0]),([0],[700]),([0],[1.5]),([0,1],[0])]:
            with self.assertRaises(ValueError):preprocess(t,u,c)
    def test_splits_are_fixed_disjoint_all_class(self):
        c=dict(classes=20,split_seed=64001,panel_seed=64003,validation_per_class=3,panel_per_class=1)
        labels=np.repeat(np.arange(20),8);a=split_indices(labels,c)
        self.assertEqual(a,split_indices(labels,c));self.assertEqual(len(a['train']),100)
        self.assertEqual(len(a['validation']),60);self.assertFalse(set(a['train'])&set(a['validation']))
        self.assertEqual(set(labels[a['panel']]),set(range(20)))
    def test_dense_forward_and_multiclass_gradients(self):
        import torch
        from train_phase6b import dense_forward,features
        from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
        from tempocert_snn.training.harness import batch_logits,numpy_snapshot
        torch.manual_seed(65011)
        m=TorchSoftResetLIFClassifier(2,[3],20,[.875],[1.],dtype=torch.float64)
        with torch.no_grad():
            m.layers[0].weight.uniform_(.2,.8);m.readout_weight.normal_(0,.1)
        streams=[EventStream.from_pairs(4,2,[(0,0),(0,1)]),EventStream.from_pairs(4,2,[(1,2),(1,3)])]
        x=torch.tensor(np.stack([s.to_dense() for s in streams]),dtype=torch.float64)
        logits,counts=dense_forward(m,x,True)
        self.assertTrue(torch.equal(logits,batch_logits(m,streams,surrogate=True)))
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,19])).backward()
        self.assertGreater(float(m.layers[0].weight.grad.abs().sum()),0.)
        oracle=MulticlassDyadicOracle(numpy_snapshot(m))
        for j,s in enumerate(streams):self.assertEqual(counts[j].tolist(),oracle.simulate(s.to_dense(),j)['counts'])
        self.assertEqual(tuple(features(x,2).shape),(2,4))
if __name__=='__main__':unittest.main()
