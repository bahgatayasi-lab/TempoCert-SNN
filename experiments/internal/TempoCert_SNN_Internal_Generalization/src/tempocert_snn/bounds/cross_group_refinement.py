"""Merge fixed disjoint cache groups using a bounded outward joint-prefix DP."""
from dataclasses import asdict
import hashlib,json,math,time
import numpy as np
from tempocert_snn.bounds.cached_readout import CountGroup,decode_cache,hidden_fingerprint,cached_readout_bound
from tempocert_snn.bounds.joint_prefix_dp import prefix_joint_group_bound
from tempocert_snn.bounds.prefix_correlation import _count_contribution
from tempocert_snn.bounds.polynomial_transport import sub,down


def digest(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build_cross_group_cache(model,stream,epsilon,baseline,*,group_work=10000,max_merges=2,max_boxes=10000,joint=True):
    if hidden_fingerprint(model)!=baseline.hidden_sha256:raise ValueError('stale baseline')
    if (stream.horizon,stream.n_lines,epsilon,tuple((e.line,e.time) for e in stream.events))!=(baseline.horizon,baseline.n_lines,baseline.epsilon,baseline.events):raise ValueError('stream/threat mismatch')
    if any(type(x) is not int or x<1 for x in [group_work,max_merges,max_boxes]):raise ValueError('positive integer budgets')
    if max_merges>4:raise ValueError('at most four merges')
    groups=list(baseline.prefix_groups)
    d=model.readout_weight[0]-model.readout_weight[1]
    # Deterministic source-head heuristic, fixed before any diagnostic audit.
    def score(i):
        g=groups[i];v=np.asarray(g.vectors,dtype=float)@d[list(g.neurons)]
        return float(np.max(v)-np.min(v))
    candidates=sorted([i for i,g in enumerate(groups) if len(g.vectors)>1],key=lambda i:(-score(i),groups[i].neurons))[:2*max_merges]
    planned=list(zip(candidates[::2],candidates[1::2])) if joint else [(i,) for i in candidates]
    replaced=set();merged=[];attempts=[];start=time.perf_counter()
    for ids in planned:
        originals=[groups[i] for i in ids];neurons=tuple(sorted(j for g in originals for j in g.neurons))
        budget=group_work if joint else max(1,group_work//2)
        r=prefix_joint_group_bound(model,stream,epsilon,0,list(neurons),list(baseline.tracked_lines),boxes_per_key=4,max_work=budget,max_boxes=max_boxes)
        info=dict(groups=list(ids),neurons=list(neurons),**{k:v for k,v in r.items() if k not in ['count_vectors','count_lower','count_upper','lower_contributions']})
        if r['status']=='complete':
            # Intersect sound joint enclosure with both original group sets.
            positions={j:i for i,j in enumerate(neurons)}
            def allowed(g,v):
                projected=tuple(v[positions[j]] for j in g.neurons)
                if g.source=='prefix_complete':return projected in set(g.vectors)
                # Corner vectors represent a box, not a finite count set.
                return all(min(c[k] for c in g.vectors)<=x<=max(c[k] for c in g.vectors) for k,x in enumerate(projected))
            vectors=tuple(tuple(v) for v in r['count_vectors'] if all(allowed(g,v) for g in originals))
            if not vectors:raise AssertionError('empty intersection of sound enclosures')
            merged.append(CountGroup(neurons,vectors,'joint_prefix_complete' if joint else 'within_prefix_complete'));replaced.update(ids);info['retained_vectors']=len(vectors)
        attempts.append(info)
    final=merged+[g for i,g in enumerate(groups) if i not in replaced]
    payload=dict(baseline=baseline.encoded(),groups=[asdict(g) for g in final],attempts=attempts,mode='joint' if joint else 'within',group_work=group_work,max_merges=max_merges,max_boxes=max_boxes,work=sum(r['work'] for r in attempts),completed_merges=len(merged),seconds=time.perf_counter()-start)
    return dict(payload=payload,sha256=digest(payload))


def decode_cross_group_cache(encoded):
    p=encoded['payload']
    if digest(p)!=encoded['sha256']:raise ValueError('joint cache integrity mismatch')
    baseline=decode_cache(p['baseline']);groups=[];used=[]
    for g in p['groups']:
        neurons=tuple(g['neurons']);vectors=tuple(tuple(v) for v in g['vectors'])
        if not 1<=len(neurons)<=4 or not vectors:raise ValueError('group width/vectors')
        if any(type(j) is not int for j in neurons):raise ValueError('neuron indices')
        if any(len(v)!=len(neurons) or any(type(c) is not int or not 0<=c<=baseline.horizon for c in v) for v in vectors):raise ValueError('count vectors')
        used.extend(neurons);groups.append(CountGroup(neurons,vectors,g['source']))
    if sorted(used)!=list(range(baseline.width)):raise ValueError('joint groups must partition neurons')
    return baseline,tuple(groups)


def cross_group_bound(model,encoded,target,*,guard=1e-9):
    baseline,groups=decode_cross_group_cache(encoded)
    old=cached_readout_bound(model,baseline,target,guard=guard)
    if old['status']!='complete':return old
    if not math.isfinite(guard) or guard<=0:raise ValueError('guard')
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            value=float(sub((model.readout_bias[target],)*2,(model.readout_bias[1-target],)*2)[0])
            for g in groups:
                v=min(_count_contribution(model,list(g.neurons),c,target,1-target) for c in g.vectors)
                value=float(down(value+v))
            if not math.isfinite(value):raise FloatingPointError('nonfinite joint margin')
    except FloatingPointError:
        return dict(status='complete_bound',lower_margin=old['lower_margin'],baseline_margin=old['lower_margin'],certified=old['certified'],numerical_fallback=True)
    value=max(old['lower_margin'],value)
    return dict(status='complete_bound',lower_margin=value,baseline_margin=old['lower_margin'],certified=value>guard,numerical_fallback=False,completed_merges=encoded['payload']['completed_merges'],work=encoded['payload']['work'])
