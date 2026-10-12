"""Exact single-layer binary64 forward using integer dyadic state scaling.

This is an evaluation oracle, never a scalable certificate. Binary64 values
have power-of-two denominators; integer shifts preserve the exact Fraction
recurrence while avoiding repeated rational gcd reductions.
"""
from fractions import Fraction as F
import numpy as np

class DyadicSingleLayerOracle:
 def __init__(self,model):
  if len(model.layers)!=1 or model.n_classes!=2:raise ValueError('single-layer binary classifier required')
  self.model=model;l=model.layers[0];self.width=l.out_features;self.lines=l.in_features
  values=[float(v) for v in l.weight.flat]+[float(v) for v in l.bias]+[float(l.theta)]
  self.p=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in values)
  def scaled(v):
   n,d=float(v).as_integer_ratio();return n<<(self.p-(d.bit_length()-1))
  self.weights=[[scaled(v) for v in row] for row in l.weight];self.bias=[scaled(v) for v in l.bias];self.theta=scaled(l.theta);self.beta,self.bd=float(l.beta).as_integer_ratio();self.bp=self.bd.bit_length()-1;self.drives={}
 def simulate(self,dense,target):
  x=np.asarray(dense)
  if x.ndim!=2 or x.shape[1]!=self.lines or not len(x) or not np.all((x==0)|(x==1)) or target not in [0,1]:raise ValueError('binary time-major input and target required')
  u=[0]*self.width;previous=[0]*self.width;counts=[0]*self.width;shift=0
  for row in x:
   key=tuple(map(int,row));drive=self.drives.get(key)
   if drive is None:
    drive=[b+sum(w*v for w,v in zip(ww,key)) for ww,b in zip(self.weights,self.bias)];self.drives[key]=drive
   shift+=self.bp;threshold=self.theta<<shift
   u=[self.beta*v+((d-self.theta*s)<<shift) for v,d,s in zip(u,drive,previous)]
   previous=[int(v>=threshold) for v in u];counts=[a+b for a,b in zip(counts,previous)]
  m=self.model;diff=[F(float(a))-F(float(b)) for a,b in zip(m.readout_weight[target],m.readout_weight[1-target])];margin=F(float(m.readout_bias[target]))-F(float(m.readout_bias[1-target]))+sum((w*n for w,n in zip(diff,counts)),F(0))
  return counts,margin
