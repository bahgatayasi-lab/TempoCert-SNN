"""Single-layer discrete-event count bounds via merged temporal states.

For each neuron keep (used-event bitmask, total spikes, previous spike) and an
interval of membranes. Legal input choices preserve indivisible events and
capacity. Intervals with identical keys merge by hull. Neurons are bounded
separately: output correlations can still be lost. This is a bounded diagnostic
DP, exponential in event count, not a differentiable large-scale certifier.
"""
import itertools
import math
import numpy as np
import torch
from tempocert_snn.bounds.transport import build_transport_outer_relaxation


class DPBudgetExceeded(RuntimeError):pass


def discrete_count_bound(model, stream, epsilon, target_class, *, max_events=12,
                         max_states=100000, max_work=2000000, guard=1e-9):
    if len(model.layers)!=1:raise ValueError('Phase 1G supports exactly one LIF layer')
    if type(target_class) is not int or not 0<=target_class<model.n_classes:raise ValueError('invalid target')
    if stream.n_lines!=model.input_features:raise ValueError('input size mismatch')
    if not math.isfinite(guard) or guard<=0:raise ValueError('invalid guard')
    if any(type(v) is not int or v<1 for v in (max_events,max_states,max_work)):raise ValueError('invalid budgets')
    support=build_transport_outer_relaxation(stream,epsilon).candidate_mask
    E=len(stream.events);T=stream.horizon
    if E>max_events:
        return dict(status='budget_exhausted',reason='max_events',lower_margin=None,certified=False)
    layer=model.layers[0]
    if model.state_dtype!=torch.float64:raise ValueError('Phase 1G audit requires float64')
    W=layer.weight.detach().cpu().numpy();b=layer.bias.detach().cpu().numpy()
    beta=float(layer.beta);theta=float(layer.theta)
    R=model.readout_weight.detach().cpu().numpy();rb=model.readout_bias.detach().cpu().numpy()
    if not all(np.isfinite(a).all() for a in (W,b,R,rb)) or not (0<=beta<=1 and math.isfinite(theta) and theta>0):raise ValueError('invalid model')
    full=(1<<E)-1
    deadline=[int(np.flatnonzero(row)[-1]) for row in support]
    choices_cache={};work=0;peak=0;merges=0;unstable=0
    def choices(t,used):
        nonlocal work
        key=(t,used)
        if key in choices_cache:return choices_cache[key]
        missing=[e for e in range(E) if not used>>e&1]
        if any(deadline[e]<t for e in missing):return []
        mandatory={e for e in missing if deadline[e]==t}
        available=[e for e in missing if support[e,t]]
        optional=[e for e in available if e not in mandatory]
        result=[]
        for bits in itertools.product((0,1),repeat=len(optional)):
            work+=1
            if work>max_work:raise DPBudgetExceeded('max_work')
            emitted=list(mandatory)+[e for e,v in zip(optional,bits) if v]
            lines=[stream.events[e].line for e in emitted]
            if len(set(lines))!=len(lines):continue
            new=used
            x=np.zeros(stream.n_lines)
            for e in emitted:new|=1<<e;x[stream.events[e].line]=1.
            result.append((new,W@x+b))
        choices_cache[key]=result
        return result
    lows=[];highs=[]
    try:
        for neuron in range(W.shape[0]):
            states={(0,0,0):(0.,0.)}
            for t in range(T):
                nxt={}
                def insert(key,lo,hi):
                    nonlocal merges
                    if key in nxt:
                        a,c=nxt[key];nxt[key]=(min(a,lo),max(c,hi));merges+=1
                    else:nxt[key]=(lo,hi)
                    if len(nxt)>max_states:raise DPBudgetExceeded('max_states')
                for (used,count,previous),(lo,hi) in states.items():
                    for new,drive in choices(t,used):
                        work+=1
                        if work>max_work:raise DPBudgetExceeded('max_work')
                        l=beta*lo+drive[neuron]-theta*previous
                        u=beta*hi+drive[neuron]-theta*previous
                        if not np.isfinite(l+u):raise FloatingPointError('nonfinite membrane interval')
                        if l<theta:
                            # Closed upper endpoint safely overapproximates the strict off branch.
                            insert((new,count,0),l,min(u,theta))
                        if u>=theta:insert((new,count+1,1),max(l,theta),u)
                        if l<theta<=u:unstable+=1
                states=nxt;peak=max(peak,len(states))
            counts=[c for (used,c,sp) in states if used==full]
            if not counts:raise AssertionError('identity schedule disappeared')
            lows.append(min(counts));highs.append(max(counts))
    except DPBudgetExceeded as error:
        return dict(status='budget_exhausted',reason=str(error),lower_margin=None,
                    certified=False,work=work,peak_states=peak)
    lo=np.array(lows);hi=np.array(highs)
    competitors=[k for k in range(model.n_classes) if k!=target_class]
    d=R[target_class][None,:]-R[competitors]
    margins=rb[target_class]-rb[competitors]+(np.maximum(d,0)*lo+np.minimum(d,0)*hi).sum(1)
    lower=float(margins.min())
    return dict(status='complete',lower_margin=lower,certified=lower>guard,
        count_lower=lows,count_upper=highs,pairwise_lower_margins=margins.tolist(),
        work=work,peak_states=peak,interval_merges=merges,unstable_splits=unstable,
        cached_event_states=len(choices_cache))
