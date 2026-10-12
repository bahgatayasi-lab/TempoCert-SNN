"""Exact-real arbitrary fixed temporal kernels and inherited exact matching."""
from fractions import Fraction as F
from math import lcm
import numpy as np
from .linear_retiming import TemporalLinearOracle

class KernelLinearOracle(TemporalLinearOracle):
 def __init__(self,state,kernel,n_lines):
  def array(v):return np.asarray(v.detach().cpu().numpy() if hasattr(v,'detach') else v,dtype=float)
  kernel=array(kernel)
  if kernel.ndim!=2 or min(kernel.shape)<1 or not np.isfinite(kernel).all() or type(n_lines) is not int or n_lines<1:raise ValueError('kernel/lines')
  self.horizon,self.centers=kernel.shape;self.lines=n_lines;self.block=None;self.kernel=kernel.copy();width=self.centers*n_lines
  w=array(state['weight']);b=array(state['bias']);mean=array(state['mean']);sd=array(state['scale'])
  if w.shape!=(2,width) or b.shape!=(2,) or mean.shape!=(width,) or sd.shape!=(width,) or not all(np.isfinite(v).all() for v in [w,b,mean,sd]) or not (sd>0).all():raise ValueError('linear state')
  self.coeff=[(F(float(a))-F(float(b)))/F(float(s)) for a,b,s in zip(w[0],w[1],sd)]
  self.intercept=F(float(b[0]))-F(float(b[1]))-sum((v*F(float(m)) for v,m in zip(self.coeff,mean)),F(0));kk=[[F(float(v)) for v in row] for row in kernel]
  self.costs=[[sum((kk[t][j]*self.coeff[j*n_lines+line] for j in range(self.centers) if kk[t][j]),F(0)) for t in range(self.horizon)] for line in range(n_lines)]
  self.denoms=[lcm(*(v.denominator for v in row)) for row in self.costs];self.integers=[[int(v*den) for v in row] for row,den in zip(self.costs,self.denoms)]
