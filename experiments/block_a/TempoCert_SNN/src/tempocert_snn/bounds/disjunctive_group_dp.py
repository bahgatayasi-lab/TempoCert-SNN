"""Phase 1I finite disjunction of membrane boxes per grouped temporal key.
At most K boxes are retained per key. Overflow merges two boxes by hull;
no reachable state is dropped. This does not promise monotonic raw bounds in K.
"""
import itertools,math
import numpy as np
import torch
from tempocert_snn.bounds.transport import build_transport_outer_relaxation
from tempocert_snn.bounds.discrete_count_dp import DPBudgetExceeded


def make_groups(model,mode='adjacent',size=2):
    if mode not in ('adjacent','readout_norm'):raise ValueError('unknown grouping')
    if type(size) is not int or size<1 or size>4:raise ValueError('group size must be 1..4')
    n=model.layers[0].out_features
    order=list(range(n))
    if mode=='readout_norm':
        r=model.readout_weight.detach().cpu().numpy()
        # Class-invariant readout spread, fixed by weights, no labels or oracle.
        scores=np.ptp(r,axis=0)
        order=sorted(order,key=lambda i:(-float(scores[i]),i))
    return [order[i:i+size] for i in range(0,n,size)]


def disjunctive_group_count_bound(model,stream,epsilon,target_class,*,groups=None,max_events=12,
                      max_states=100000,max_work=2000000,guard=1e-9,boxes_per_key=1):
    if type(boxes_per_key) is not int or boxes_per_key<1 or boxes_per_key>16:raise ValueError('boxes_per_key must be 1..16')
    if len(model.layers)!=1:raise ValueError('one LIF layer required')
    if model.state_dtype!=torch.float64:raise ValueError('float64 required')
    if stream.n_lines!=model.input_features:raise ValueError('input size mismatch')
    if type(target_class) is not int or not 0<=target_class<model.n_classes:raise ValueError('target')
    if not math.isfinite(guard) or guard<=0:raise ValueError('guard')
    if any(type(v) is not int or v<1 for v in (max_events,max_states,max_work)):raise ValueError('budgets')
    L=model.layers[0];N=L.out_features
    if groups is None:groups=make_groups(model)
    flat=[i for g in groups for i in g]
    if any(not g or len(g)>4 for g in groups) or any(type(i) is not int for i in flat) or sorted(flat)!=list(range(N)):
        raise ValueError('groups must partition neuron indices exactly, size <=4')
    support=build_transport_outer_relaxation(stream,epsilon).candidate_mask
    E=len(stream.events)
    if E>max_events:return dict(status='budget_exhausted',reason='max_events',lower_margin=None,certified=False)
    W=L.weight.detach().cpu().numpy();b=L.bias.detach().cpu().numpy();beta=float(L.beta);theta=float(L.theta)
    R=model.readout_weight.detach().cpu().numpy();rb=model.readout_bias.detach().cpu().numpy()
    if not all(np.isfinite(x).all() for x in (W,b,R,rb)) or not (0<=beta<=1 and math.isfinite(theta) and theta>0):raise ValueError('invalid parameters')
    full=(1<<E)-1;deadline=[int(np.flatnonzero(row)[-1]) for row in support]
    cache={};work=0;peak=0;merge_count=0;group_results=[]
    competitors=[i for i in range(model.n_classes) if i!=target_class]
    margins=rb[target_class]-rb[competitors]
    def tick():
        nonlocal work
        work+=1
        if work>max_work:raise DPBudgetExceeded('max_work')
    def choices(t,used):
        key=(t,used)
        if key in cache:return cache[key]
        missing=[e for e in range(E) if not used>>e&1]
        if any(deadline[e]<t for e in missing):return []
        must=[e for e in missing if deadline[e]==t]
        optional=[e for e in missing if support[e,t] and e not in must]
        vals=[]
        for bits in itertools.product((0,1),repeat=len(optional)):
            tick();emit=must+[e for e,v in zip(optional,bits) if v]
            lines=[stream.events[e].line for e in emit]
            if len(lines)!=len(set(lines)):continue
            new=used;x=np.zeros(stream.n_lines)
            for e in emit:new|=1<<e;x[stream.events[e].line]=1.
            vals.append((new,W@x+b))
        cache[key]=vals;return vals
    try:
        for g in groups:
            n=len(g);zero=(0,)*n
            states={(0,zero,zero):[(np.zeros(n),np.zeros(n))]}
            for t in range(stream.horizon):
                nxt={}; live_boxes=0
                for (used,counts,sp),boxes in states.items():
                    for lo,hi in boxes:
                        for new,drive in choices(t,used):
                            l=beta*lo+drive[g]-theta*np.array(sp)
                            u=beta*hi+drive[g]-theta*np.array(sp)
                            if not np.isfinite(l+u).all():raise FloatingPointError('membranes')
                            branches=[]
                            for j in range(n):
                                opts=[]
                                if l[j]<theta:opts.append((0,l[j],min(u[j],theta)))
                                if u[j]>=theta:opts.append((1,max(l[j],theta),u[j]))
                                branches.append(opts)
                            for chosen in itertools.product(*branches):
                                tick();spikes=tuple(x[0] for x in chosen)
                                key=(new,tuple(c+s for c,s in zip(counts,spikes)),spikes)
                                a=np.array([x[1] for x in chosen]);c=np.array([x[2] for x in chosen])
                                bucket=nxt.setdefault(key,[])
                                if any(np.array_equal(a,oldlo) and np.array_equal(c,oldhi) for oldlo,oldhi in bucket):
                                    continue
                                bucket.append((a,c));live_boxes+=1
                                if len(bucket)>boxes_per_key:
                                    candidates=itertools.combinations(range(len(bucket)),2)
                                    i,j=min(candidates,key=lambda ij:(float((np.maximum(bucket[ij[0]][1],bucket[ij[1]][1])-np.minimum(bucket[ij[0]][0],bucket[ij[1]][0])).sum()),ij))
                                    merged=(np.minimum(bucket[i][0],bucket[j][0]),np.maximum(bucket[i][1],bucket[j][1]))
                                    bucket[i]=merged;bucket.pop(j);live_boxes-=1;merge_count+=1
                                if live_boxes>max_states:raise DPBudgetExceeded('max_states')
                states=nxt;peak=max(peak,live_boxes)
            counts=sorted({c for (used,c,sp) in states if used==full})
            if not counts:raise AssertionError('lost feasible schedule')
            C=np.array(counts);d=R[target_class,g][None,:]-R[np.ix_(competitors,g)]
            contrib=(C@d.T).min(0);margins+=contrib
            group_results.append(dict(neurons=g,count_vectors=counts,lower_contributions=contrib.tolist()))
    except DPBudgetExceeded as error:
        return dict(status='budget_exhausted',reason=str(error),lower_margin=None,certified=False,work=work,peak_states=peak)
    lower=float(margins.min())
    return dict(status='complete',lower_margin=lower,certified=lower>guard,
        pairwise_lower_margins=margins.tolist(),groups=group_results,work=work,peak_states=peak,interval_merges=merge_count,boxes_per_key=boxes_per_key)
