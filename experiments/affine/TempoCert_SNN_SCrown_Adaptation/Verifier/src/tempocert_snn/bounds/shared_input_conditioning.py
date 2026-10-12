"""A shared finite input cover; group supports are summed before minimizing cases.

At most two first occupied input slots are conditioned. This is not enumeration
of complete event schedules. All partial calls fall back to a full-domain group.
"""
from dataclasses import asdict
import itertools,json,hashlib,math,time
import numpy as np
from tempocert_snn.bounds.cached_readout import CountGroup,decode_cache,hidden_fingerprint,cached_readout_bound
from tempocert_snn.bounds.conditioned_prefix_dp import conditioned_prefix_group_bound
from tempocert_snn.bounds.prefix_correlation import _count_contribution
from tempocert_snn.bounds.polynomial_transport import sub,down


def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def first_slot_cover(stream,epsilon,tracked_lines):
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    if len(tracked_lines)>2 or len(set(tracked_lines))!=len(tracked_lines) or any(type(l) is not int or not 0<=l<stream.n_lines for l in tracked_lines):raise ValueError('tracked lines')
    selected=[l for l in tracked_lines if any(e.line==l for e in stream.events)]
    choices=[]
    for line in selected:
        t=min(e.time for e in stream.events if e.line==line)
        choices.append(range(max(0,t-epsilon),min(stream.horizon-1,t+epsilon)+1))
    return [dict(zip(selected,slots)) for slots in itertools.product(*choices)]


def build_shared_input_cache(model,stream,epsilon,baseline,*,max_work=100000,max_cases=9,max_boxes=10000):
    if hidden_fingerprint(model)!=baseline.hidden_sha256:raise ValueError('stale baseline')
    if (stream.horizon,stream.n_lines,epsilon,tuple((e.line,e.time) for e in stream.events))!=(baseline.horizon,baseline.n_lines,baseline.epsilon,baseline.events):raise ValueError('stream/threat mismatch')
    if any(type(v) is not int or v<1 for v in [max_work,max_cases,max_boxes]) or max_cases>9:raise ValueError('positive budgets; at most nine cases')
    cases=first_slot_cover(stream,epsilon,baseline.tracked_lines)
    # Never truncate a cover. A cap smaller than the full cover yields baseline.
    if len(cases)>max_cases:
        p=dict(baseline=baseline.encoded(),cases=[],status='case_cap_fallback',work=0,max_work=max_work,max_cases=max_cases,max_boxes=max_boxes,seconds=0.,completed_calls=0,incomplete_calls=0)
        return dict(payload=p,sha256=digest(p))
    d=model.readout_weight[0]-model.readout_weight[1]
    def score(g):
        v=np.asarray(g.vectors,dtype=float)@d[list(g.neurons)]
        return float(np.max(v)-np.min(v))
    order=sorted(range(len(baseline.prefix_groups)),key=lambda i:(-score(baseline.prefix_groups[i]),baseline.prefix_groups[i].neurons))
    spent=0;leaves=[];completed=0;incomplete=0;started=time.perf_counter()
    for condition in cases:
        groups=list(baseline.prefix_groups);attempts=[]
        for i in order:
            original=groups[i]
            if len(original.vectors)==1:continue
            if spent>=max_work:
                incomplete+=1;attempts.append(dict(group=i,status='budget_fallback',work=0));continue
            r=conditioned_prefix_group_bound(model,stream,epsilon,0,list(original.neurons),list(baseline.tracked_lines),boxes_per_key=4,max_work=max_work-spent,max_boxes=max_boxes,first_times=condition)
            spent+=r['work'];attempts.append(dict(group=i,**{k:v for k,v in r.items() if k not in ['count_vectors','count_lower','count_upper','lower_contributions']}))
            if r['status']=='complete':
                allowed=set(original.vectors)
                vectors=tuple(tuple(v) for v in r['count_vectors'] if (tuple(v) in allowed if original.source=='prefix_complete' else all(min(c[k] for c in original.vectors)<=x<=max(c[k] for c in original.vectors) for k,x in enumerate(v))))
                if not vectors:raise AssertionError('empty intersection of sound count enclosures')
                groups[i]=CountGroup(original.neurons,vectors,'conditioned_complete');completed+=1
            else:incomplete+=1
        leaves.append(dict(first_times=[[l,t] for l,t in condition.items()],groups=[asdict(g) for g in groups],attempts=attempts))
    p=dict(baseline=baseline.encoded(),cases=leaves,status='complete_cover',work=spent,max_work=max_work,max_cases=max_cases,max_boxes=max_boxes,seconds=time.perf_counter()-started,completed_calls=completed,incomplete_calls=incomplete)
    return dict(payload=p,sha256=digest(p))


def decode_shared_input_cache(encoded):
    p=encoded['payload']
    if digest(p)!=encoded['sha256']:raise ValueError('shared cache integrity mismatch')
    baseline=decode_cache(p['baseline']);leaves=[]
    if p['status']=='case_cap_fallback':
        if p['cases']:raise ValueError('fallback cannot contain a partial cover')
        return baseline,[]
    if p['status']!='complete_cover':raise ValueError('cache status')
    from tempocert_snn.events import EventStream
    stream=EventStream.from_pairs(baseline.horizon,baseline.n_lines,baseline.events)
    expected=first_slot_cover(stream,baseline.epsilon,baseline.tracked_lines)
    actual=[dict(c['first_times']) for c in p['cases']]
    if actual!=expected:raise ValueError('incomplete or changed conditioning cover')
    for c in p['cases']:
        groups=[]
        if len(c['groups'])!=len(baseline.prefix_groups):raise ValueError('group count')
        for g,original in zip(c['groups'],baseline.prefix_groups):
            neurons=tuple(g['neurons']);vectors=tuple(tuple(v) for v in g['vectors'])
            if neurons!=original.neurons or not vectors:raise ValueError('fixed original partition required')
            if any(len(v)!=len(neurons) or any(type(x) is not int or not 0<=x<=baseline.horizon for x in v) for v in vectors):raise ValueError('count vectors')
            groups.append(CountGroup(neurons,vectors,g['source']))
        leaves.append((dict(c['first_times']),tuple(groups)))
    return baseline,leaves


def shared_input_bound(model,encoded,target,*,guard=1e-9):
    baseline,leaves=decode_shared_input_cache(encoded);old=cached_readout_bound(model,baseline,target,guard=guard)
    if old['status']!='complete':return old
    if not leaves:return dict(status='complete_bound',shared_margin=old['lower_margin'],independent_margin=old['lower_margin'],baseline_margin=old['lower_margin'],certified=old['certified'],case_cap_fallback=True)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            bias=float(sub((model.readout_bias[target],)*2,(model.readout_bias[1-target],)*2)[0])
            contributions=[];margins=[]
            for condition,groups in leaves:
                values=[min(_count_contribution(model,list(g.neurons),v,target,1-target) for v in g.vectors) for g in groups]
                contributions.append(values);value=bias
                for v in values:value=float(down(value+v))
                margins.append(value)
            independent=bias
            for i in range(len(contributions[0])):independent=float(down(independent+min(v[i] for v in contributions)))
            shared=min(margins)
            if not all(math.isfinite(v) for v in [independent,shared]):raise FloatingPointError('nonfinite margin')
    except FloatingPointError:
        independent=shared=old['lower_margin']
    independent=max(old['lower_margin'],independent);shared=max(old['lower_margin'],independent,shared)
    return dict(status='complete_bound',shared_margin=shared,independent_margin=independent,baseline_margin=old['lower_margin'],certified=shared>guard,cases=len(leaves),case_cap_fallback=False)
