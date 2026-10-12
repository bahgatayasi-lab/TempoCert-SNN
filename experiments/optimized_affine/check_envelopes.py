"""Exact endpoint and one-sided-limit checks for every candidate envelope."""
from fractions import Fraction as F
from optimized_adapter import envelopes
import json
checks=0
for l,u in [(F(-2),F(3)),(F(0),F(1)),(F(1),F(1)),(F(-1),F(0)),(F(0),F(2)),(F(1),F(4))]:
 th=F(1)
 for a in [F(0),F(1,2),F(1)]:
  for b in [F(0),F(1,2),F(1)]:
   lo,hi=envelopes(l,u,th,a,b)
   for v in set([l,u,*([th] if l<=th<=u else [])]):
    s=int(v>=th);assert lo[0]*v+lo[1]<=s<=hi[0]*v+hi[1];checks+=1
   if l<th<=u:
    # Left-limit value has s=0; the threshold itself has s=1.
    assert lo[0]*th+lo[1]<=0<=hi[0]*th+hi[1];checks+=1
print(json.dumps({'status':'passed','endpoint_and_left_limit_checks':checks}))
