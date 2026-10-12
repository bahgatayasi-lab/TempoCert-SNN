"""Bounded event-support partitioning: diagnostic refinement, not ET-CROWN.

Every live leaf covers all legal assignments in its restricted support. A
binary split partitions integer destinations of one source event. Fractional
mixtures across children need not be covered: the claim is about legal discrete
schedules. A per-line bipartite matching test discards only infeasible branches.
No exhaustive oracle is called by the refinement algorithm.
"""
import math
import numpy as np
import torch
from tempocert_snn.bounds.transport import build_transport_outer_relaxation
from tempocert_snn.bounds.torch_et_ibp import torch_event_transport_ibp


def feasible_support(stream, mask):
    """Exact existence of a capacity-one assignment, independently per line."""
    for line in range(stream.n_lines):
        ids=[i for i,e in enumerate(stream.events) if e.line==line]
        matched={}
        def augment(i,visited):
            for t in np.flatnonzero(mask[i]).tolist():
                if t in visited:continue
                visited.add(t)
                if t not in matched or augment(matched[t],visited):
                    matched[t]=i
                    return True
            return False
        for i in ids:
            if not augment(i,set()):return False
    return True


@torch.no_grad()
def partition_bound(model,stream,epsilon,target_class,*,max_splits=0,guard=1e-9,
                    threshold_relaxation='interval'):
    """At most 1+2*max_splits bound calls. All remaining leaves are retained.

    Minimum over covering leaves is a global lower bound even at budget stop.
    Child scalar margins inherit max(parent_bound, raw_child_bound), so the
    aggregate never weakens. Positive leaves are retained but not split.
    Singleton unresolved leaves remain non-certified; no optimistic discarding.
    """
    if type(max_splits) is not int or max_splits<0:raise ValueError('invalid split budget')
    if not math.isfinite(guard) or guard<=0:raise ValueError('guard must be positive')
    mask=build_transport_outer_relaxation(stream,epsilon).candidate_mask
    calls=0
    def bound(m):
        nonlocal calls
        calls+=1
        v=float(torch_event_transport_ibp(model,stream,epsilon,target_class=target_class,
            threshold_relaxation=threshold_relaxation,candidate_mask=m).certified_margin)
        if not math.isfinite(v):raise FloatingPointError('nonfinite branch bound')
        return v
    first=bound(mask)
    leaves=[dict(mask=mask,lower=first,depth=0)]
    history=[dict(splits=0,lower_margin=first,leaves=1,bound_calls=calls)]
    pruned=0
    for step in range(max_splits):
        eligible=[i for i,l in enumerate(leaves) if l['lower']<=guard and
                  bool((l['mask'].sum(axis=1)>1).any())]
        if not eligible:break
        i=min(eligible,key=lambda i:leaves[i]['lower'])
        parent=leaves[i]
        event=int(np.argmax(parent['mask'].sum(axis=1)))
        times=np.flatnonzero(parent['mask'][event])
        children=[]
        for half in (times[:len(times)//2],times[len(times)//2:]):
            child=parent['mask'].copy();child[event]=False;child[event,half]=True
            if not feasible_support(stream,child):pruned+=1;continue
            children.append(dict(mask=child,lower=max(parent['lower'],bound(child)),depth=parent['depth']+1))
        if not children:raise AssertionError('feasible parent lost all children')
        leaves[i:i+1]=children
        history.append(dict(splits=step+1,lower_margin=min(l['lower'] for l in leaves),
                            leaves=len(leaves),bound_calls=calls))
    lower=min(l['lower'] for l in leaves)
    singleton=sum(bool((l['mask'].sum(axis=1)==1).all()) for l in leaves)
    return dict(lower_margin=lower,certified=lower>guard,root_lower=first,
        splits=len(history)-1,leaves=len(leaves),singleton_leaves=singleton,
        bound_calls=calls,infeasible_children_pruned=pruned,
        all_leaves_singleton=singleton==len(leaves),history=history,
        leaf_supports=[dict(destinations=[np.flatnonzero(row).tolist() for row in l['mask']],
                            lower_margin=l['lower'],depth=l['depth']) for l in leaves])
