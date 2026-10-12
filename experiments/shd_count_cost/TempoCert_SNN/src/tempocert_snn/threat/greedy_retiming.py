"""Budgeted exact-margin coordinate attack; empirical, not exhaustive."""
import random
from fractions import Fraction as F
from tempocert_snn.threat.retiming import RetimingSchedule,apply_schedule,is_legal_schedule

def greedy_coordinate(stream,epsilon,target,oracle,start,start_margin,*,max_evaluations=96,seed=269,sweeps=1):
 if type(max_evaluations) is not int or max_evaluations<1 or type(sweeps) is not int or sweeps<1 or type(epsilon) is not int or epsilon<0:raise ValueError('attack budgets')
 if not is_legal_schedule(stream,start,epsilon):raise ValueError('illegal start')
 shifts=list(start.shifts);current=F(start_margin);queries=[];path=[dict(shifts=shifts.copy(),margin=str(current))];order=list(range(len(stream.events)));random.Random(seed).shuffle(order);neighbors={}
 for line in range(stream.n_lines):
  ids=[i for i,e in enumerate(stream.events) if e.line==line]
  for rank,i in enumerate(ids):neighbors[i]=(ids[rank-1] if rank else None,ids[rank+1] if rank+1<len(ids) else None)
 def destination(i):return stream.events[i].time+shifts[i]
 for sweep in range(sweeps):
  for i in order:
   e=stream.events[i];left,right=neighbors[i];best=current;best_shift=shifts[i]
   for dest in range(max(0,e.time-epsilon),min(stream.horizon-1,e.time+epsilon)+1):
    if dest==destination(i) or (left is not None and dest<=destination(left)) or (right is not None and dest>=destination(right)):continue
    if len(queries)>=max_evaluations:break
    trial=shifts.copy();trial[i]=dest-e.time;q=RetimingSchedule(tuple(trial));assert is_legal_schedule(stream,q,epsilon);_,margin=oracle.simulate(apply_schedule(stream,q,epsilon),target);queries.append(dict(sweep=sweep,event=i,destination=dest,shifts=trial,margin=str(margin)))
    if margin<best:best=margin;best_shift=trial[i]
   if best<current:
    shifts[i]=best_shift;current=best;path.append(dict(shifts=shifts.copy(),margin=str(current)))
   if len(queries)>=max_evaluations:break
  if len(queries)>=max_evaluations:break
 return dict(shifts=shifts,minimum_margin=str(current),evaluations=len(queries),queries=queries,path=path,coordinate_order=order,exhaustive=False)
