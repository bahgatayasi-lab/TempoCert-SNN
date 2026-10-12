import unittest
from fractions import Fraction as F
from itertools import product
import numpy as np
from cut_cost_common import support
from check_cut_cost import input_checks
from phase6b_common import ROOT,read
from phase6a_methods import load_model
from tempocert_snn.models.lif import LIFLayer,SoftResetLIFClassifier
class Tests(unittest.TestCase):
 def test_exact_support_covers_every_integer_corner(self):
  m=SoftResetLIFClassifier((LIFLayer(np.ones((2,2)),np.zeros(2),.5,1.),),np.array([[.1,.7],[.3,-.2],[-.6,.9]]),np.array([.1,-.3,.2]));lo=[1,0];hi=[3,2]
  for target in range(3):
   margins=support(m,target,lo,hi)
   for k,v in margins.items():
    exact=min(F(float(m.readout_bias[target]))-F(float(m.readout_bias[int(k)]))+sum((F(float(m.readout_weight[target,j]))-F(float(m.readout_weight[int(k),j])))*count[j] for j in range(2)) for count in product(*[range(lo[j],hi[j]+1) for j in range(2)]));self.assertEqual(F(v),exact)
 def test_frozen_model_and_all_panel_witnesses_match(self):
  v=input_checks(read(ROOT/'configs/cut_cost.json'));self.assertEqual(v['nominal_replays'],20);self.assertEqual(v['robust_correct_upper_bound'],1)
if __name__=='__main__':unittest.main()
