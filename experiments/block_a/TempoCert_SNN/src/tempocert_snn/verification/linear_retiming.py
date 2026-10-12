"""Exact-real standardized linear head and polynomial capacitated matching.

No enumeration of full rasters. Each line's rational costs are scaled into
integers; sorted matching covers all reachable rasters under uniform windows.
"""
from fractions import Fraction as F
from math import lcm
import numpy as np
from tempocert_snn.threat.retiming import RetimingSchedule,is_legal_schedule

class TemporalLinearOracle:
 def __init__(self,state,horizon,n_lines,block_size):
  if any(type(v) is not int or v<1 for v in [horizon,n_lines,block_size]):raise ValueError('dimensions')
  self.horizon=horizon;self.lines=n_lines;self.block=block_size
  def array(v):return np.asarray(v.detach().cpu().numpy() if hasattr(v,'detach') else v,dtype=float)
  w=array(state['weight']);b=array(state['bias']);mean=array(state['mean']);sd=array(state['scale']);width=((horizon+block_size-1)//block_size)*n_lines
  if w.shape!=(2,width) or b.shape!=(2,) or mean.shape!=(width,) or sd.shape!=(width,) or not all(np.isfinite(v).all() for v in [w,b,mean,sd]) or not (sd>0).all():raise ValueError('linear state')
  self.coeff=[(F(float(a))-F(float(b)))/F(float(s)) for a,b,s in zip(w[0],w[1],sd)]
  self.intercept=F(float(b[0]))-F(float(b[1]))-sum((d*F(float(m)) for d,m in zip(self.coeff,mean)),F(0))
  self.costs=[[self.coeff[(t//block_size)*n_lines+line] for t in range(horizon)] for line in range(n_lines)]
  self.denoms=[lcm(*(v.denominator for v in row)) for row in self.costs]
  self.integers=[[int(v*den) for v in row] for row,den in zip(self.costs,self.denoms)]
 def margin(self,dense,target):
  x=np.asarray(dense)
  if x.shape!=(self.horizon,self.lines) or not np.all((x==0)|(x==1)) or type(target) is not int or target not in [0,1]:raise ValueError('input/target')
  value=self.intercept+sum((self.costs[line][t] for t,line in zip(*np.nonzero(x))),F(0))
  return value if target==0 else -value
 def minimum(self,stream,epsilon,target):
  if stream.horizon!=self.horizon or stream.n_lines!=self.lines or type(epsilon) is not int or epsilon<0 or type(target) is not int or target not in [0,1]:raise ValueError('threat/target')
  sign=1 if target==0 else -1;minimum=sign*self.intercept;shifts=[0]*len(stream.events);work=0;line_values=[]
  for line in range(self.lines):
   events=[(i,e.time) for i,e in enumerate(stream.events) if e.line==line];cost=[sign*v for v in self.integers[line]]
   if not events:line_values.append('0');continue
   previous=[None]*self.horizon;parents=[]
   for rank,(idx,time) in enumerate(events):
    current=[None]*self.horizon;parent=[None]*self.horizon;best=None;best_slot=None
    for t in range(self.horizon):
     work+=1
     if rank and t>0 and previous[t-1] is not None and (best is None or previous[t-1]<best):best=previous[t-1];best_slot=t-1
     if max(0,time-epsilon)<=t<=min(self.horizon-1,time+epsilon):
      if rank==0:current[t]=cost[t];parent[t]=-1
      elif best is not None:current[t]=best+cost[t];parent[t]=best_slot
    previous=current;parents.append(parent)
   possible=[t for t,v in enumerate(previous) if v is not None]
   if not possible:raise AssertionError('identity must be feasible')
   end=min(possible,key=lambda t:previous[t]);value=F(previous[end],self.denoms[line]);minimum+=value;line_values.append(str(value))
   for rank in range(len(events)-1,-1,-1):
    idx,time=events[rank];shifts[idx]=end-time;end=parents[rank][end]
  schedule=RetimingSchedule(tuple(shifts))
  if not is_legal_schedule(stream,schedule,epsilon):raise AssertionError('invalid minimum witness')
  return dict(minimum_margin=str(minimum),shifts=shifts,line_minima=line_values,work=work,complete=True,robust_correct=minimum>=0 if target==0 else minimum>0,strict_positive_margin=minimum>0,guard_certified=minimum>F(1e-9),arithmetic='integer-scaled exact Fraction standardized head')
