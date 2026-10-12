"""Same global work allowance for two-line and all-line prefix constructions."""
from dataclasses import asdict
import time
from tempocert_snn.bounds.cached_readout import hidden_fingerprint,CountGroup
from tempocert_snn.bounds.full_input_prefix import full_input_prefix_group_bound
from tempocert_snn.bounds.cross_group_refinement import digest,cross_group_bound


def build_budgeted_prefix(model,stream,epsilon,baseline,*,max_work,all_lines,max_boxes=2000,boxes_per_key=4):
 if type(max_work) is not int or max_work<1:raise ValueError('positive work budget')
 if stream.n_lines>8:raise ValueError('at most eight input lines')
 if hidden_fingerprint(model)!=baseline.hidden_sha256:raise ValueError('stale baseline')
 if (stream.horizon,stream.n_lines,epsilon,tuple((e.line,e.time) for e in stream.events))!=(baseline.horizon,baseline.n_lines,baseline.epsilon,baseline.events):raise ValueError('stream/threat mismatch')
 tracked=baseline.tracked_lines+tuple(l for l in range(stream.n_lines) if l not in baseline.tracked_lines) if all_lines else baseline.tracked_lines
 started=time.perf_counter();spent=0;groups=[];attempts=[];completed=0;fallback=0
 for g in baseline.prefix_groups:
  result=None
  if len(g.vectors)>1 and spent<max_work:
   result=full_input_prefix_group_bound(model,stream,epsilon,0,list(g.neurons),list(tracked),boxes_per_key=boxes_per_key,max_work=max_work-spent,max_boxes=max_boxes)
   spent+=result['work'];attempts.append(dict(neurons=list(g.neurons),**{k:v for k,v in result.items() if k not in ['count_vectors','count_lower','count_upper','lower_contributions']}))
  if result and result['status']=='complete':
   def contained(v):
    if g.source=='interval_corners':return all(min(c[k] for c in g.vectors)<=x<=max(c[k] for c in g.vectors) for k,x in enumerate(v))
    return tuple(v) in g.vectors
   vv=tuple(tuple(v) for v in result['count_vectors'] if contained(v))
   if not vv:raise AssertionError('empty sound intersection')
   groups.append(CountGroup(g.neurons,vv,'full_input_prefix_complete'));completed+=1
  else:
   groups.append(g)
   if len(g.vectors)>1:fallback+=1
 payload=dict(baseline=baseline.encoded(),groups=[asdict(g) for g in groups],attempts=attempts,tracked_lines=list(tracked),all_lines=bool(all_lines),global_work_cap=max_work,work=spent,completed_merges=completed,fallback_groups=fallback,seconds=time.perf_counter()-started)
 return dict(payload=payload,sha256=digest(payload))


def budgeted_prefix_bound(model,encoded,target):return cross_group_bound(model,encoded,target)
