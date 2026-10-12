"""Uniform sampling over distinct reachable capacity-one rasters.

Order-preserving interval matching loses no raster: sorting same-line destination
assignments preserves feasibility when ordered source windows share a radius.
It removes packet-identity permutations of identical same-line packets.
"""
from functools import lru_cache
from math import prod
from tempocert_snn.threat.retiming import RetimingSchedule,is_legal_schedule,apply_schedule

class ConstructiveRetimer:
 def __init__(self,stream,epsilon):
  if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
  self.stream=stream;self.epsilon=epsilon;self.lines=[]
  for line in range(stream.n_lines):
   pairs=[(i,e.time) for i,e in enumerate(stream.events) if e.line==line]
   self.lines.append(self._line(pairs,stream.horizon,epsilon))
  self.raster_count=prod(f(0,-1) for pairs,opts,f in self.lines)
  if self.raster_count<1:raise AssertionError('identity must be feasible')
 @staticmethod
 def _line(pairs,horizon,epsilon):
  opts=[tuple(range(max(0,t-epsilon),min(horizon-1,t+epsilon)+1)) for i,t in pairs]
  @lru_cache(None)
  def count(i,prev):
   if i==len(pairs):return 1
   return sum(count(i+1,d) for d in opts[i] if d>prev)
  return pairs,opts,count
 def schedule(self,rng=None,extreme=None):
  if extreme not in [None,'earliest','latest'] or (rng is None and extreme is None):raise ValueError('sampling mode')
  shifts=[0]*len(self.stream.events)
  for pairs,opts,count in self.lines:
   prev=-1
   for k,(idx,t) in enumerate(pairs):
    available=[(d,count(k+1,d)) for d in opts[k] if d>prev and count(k+1,d)>0]
    if extreme:dest=available[0 if extreme=='earliest' else -1][0]
    else:
     pick=rng.randrange(sum(w for d,w in available))
     for dest,w in available:
      if pick<w:break
      pick-=w
    shifts[idx]=dest-t;prev=dest
  q=RetimingSchedule(tuple(shifts));assert is_legal_schedule(self.stream,q,self.epsilon);return q
 def sample_pool(self,count,rng):
  if type(count) is not int or count<1:raise ValueError('sample budget')
  zero=RetimingSchedule((0,)*len(self.stream.events));return [zero,self.schedule(extreme='earliest'),self.schedule(extreme='latest')]+[self.schedule(rng) for _ in range(count)]
