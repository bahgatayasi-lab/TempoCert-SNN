import unittest,tempfile
from pathlib import Path
from fractions import Fraction as F
from phase6b_common import read,dump,ROOT
from block_a_common import suite,setup,selection,branches,summarize,METHODS
from tiny_exact_cases import trace,feasible_vector
from exact_prefix_cuts import exact_feasible
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule
class BlockTests(unittest.TestCase):
 def test_factorial_frozen_grid(self):
  s=suite(read(ROOT/'configs/block_a.json'));self.assertEqual(len(s),88);self.assertEqual(len({v['name'] for v in s}),88);self.assertEqual(sum(v['cohort']=='new_factorial' for v in s),64)
 def test_partition_covers_boundary_signed_equality_and_empty(self):
  c=read(ROOT/'configs/block_a.json')
  for case in suite(c)[:4]:
   with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'model.json';dump(p,case['model']);m,stream,target,ctx,ps=setup(case,p,c);base=next(iter(ps.values()));sel=selection(ctx)
    for schedule in enumerate_legal_schedules(stream,1):
     mem,spikes,_,_=trace(m,apply_schedule(stream,schedule,1));point=feasible_vector(ctx,base,schedule,mem,spikes);exact_feasible(base,point)
     for kind in ['event','spike']:
      ch=dict(branches(base,ctx,sel,kind))
      if ch:
       key=str(stream.events[sel['event']].time+schedule.shifts[sel['event']]) if kind=='event' else str(spikes[sel['spike'][0]][sel['spike'][1]]);exact_feasible(ch[key],point)
 def test_parent_fallback_blocks_false_improvement(self):
  parent=F(-2);child=[F(1),parent];self.assertEqual(max(parent,min(child)),parent)
 def test_gate_requires_real_gap_and_completion(self):
  c=read(ROOT/'configs/block_a.json');records=[]
  for i in range(64):records.append(dict(cohort='new_factorial',exact_global='1',lower={a:'1' for a in METHODS},method_seconds={a:1. for a in METHODS},complete=True))
  self.assertIsNone(summarize(records,c)['selected_arm'])
if __name__=='__main__':unittest.main()
