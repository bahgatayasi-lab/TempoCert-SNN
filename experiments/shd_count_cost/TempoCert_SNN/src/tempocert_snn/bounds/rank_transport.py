"""Complete occupied-rank cover with capacity-aware polynomial supports."""
import math
import numpy as np
from .polynomial_transport import (down,up,scale,add,sub,linear,transport_profiles,
                                  ordered_support,_count_envelope)


def rank_conditioned_support(times,horizon,epsilon,cost_lo,cost_hi,first,rank):
    """Ordered interval matching, with selected occupied rank fixed.

    For uniform windows uncrossing covers every legal raster. Conditioning is
    on occupied rank, not a labelled packet which might cross another packet.
    Infeasibility is detected using integer reachability, independent of costs.
    """
    times=sorted(times);slots=np.arange(horizon)
    if type(rank) is not int or not 0<=rank<len(times):raise ValueError('occupied rank')
    if not times:raise ValueError('cannot condition an empty line')
    low=np.zeros_like(cost_lo);high=np.zeros_like(cost_hi);reachable=np.ones(horizon,dtype=bool)
    for i,t in enumerate(times):
        a=max(0,t-epsilon);b=min(horizon-1,t+epsilon)
        allowed=(slots>=a)&(slots<=b)
        if i==rank:allowed &= slots==first
        pl=np.concatenate((np.zeros((len(low),1)) if i==0 else np.full((len(low),1),np.inf),low[:,:-1]),axis=1)
        ph=np.concatenate((np.zeros((len(high),1)) if i==0 else np.full((len(high),1),-np.inf),high[:,:-1]),axis=1)
        prior=np.ones(horizon,dtype=bool) if i==0 else np.concatenate(([False],reachable[:-1]))
        reachable=np.maximum.accumulate(allowed & prior)
        low=np.minimum.accumulate(np.where(allowed & np.isfinite(pl),down(pl+cost_lo),np.inf),axis=1)
        high=np.maximum.accumulate(np.where(allowed & np.isfinite(ph),up(ph+cost_hi),-np.inf),axis=1)
    if not reachable[-1]:return None
    if not np.isfinite(low[:,-1]).all() or not np.isfinite(high[:,-1]).all():raise FloatingPointError('nonfinite conditioned support')
    return low[:,-1],high[:,-1]


def rank_slot_profiles(stream,epsilon,beta,line=0,max_cases=3,max_support_cells=100000000,rank=-1):
    if type(epsilon) is not int or epsilon<0 or type(line) is not int or not 0<=line<stream.n_lines:raise ValueError('conditioning parameters')
    if type(max_cases) is not int or max_cases<1 or type(max_support_cells) is not int or max_support_cells<1:raise ValueError('budgets')
    if not math.isfinite(beta) or not 0<=beta<=1:raise ValueError('beta')
    times=sorted(e.time for e in stream.events if e.line==line);T=stream.horizon
    if type(rank) is not int or (times and not -len(times)<=rank<len(times)):raise ValueError('occupied rank')
    cover=list(range(max(0,times[rank]-epsilon),min(T-1,times[rank]+epsilon)+1)) if times else [None]
    estimate=2*T*T*(len(stream.events)+len(times)*len(cover))
    if len(cover)>max_cases or estimate>max_support_cells:return dict(status='resource_limit',cover=cover,cases=[],support_cells=estimate)
    base=transport_profiles(stream,epsilon,beta)
    if not times:return dict(status='complete',cover=cover,cases=[dict(first=None,profile=base)],support_cells=estimate)
    lo=np.ones(T);hi=lo.copy()
    for k in range(1,T):lo[k],hi[k]=scale((lo[k-1],hi[k-1]),beta)
    cl=np.zeros((T,T));ch=cl.copy()
    for t in range(T):cl[t,:t+1]=lo[t::-1];ch[t,:t+1]=hi[t::-1]
    cl=np.concatenate((cl,np.eye(T)));ch=np.concatenate((ch,np.eye(T)));cases=[]
    for first in cover:
        support=rank_conditioned_support(times,T,epsilon,cl,ch,first,rank % len(times))
        if support is None:cases.append(dict(first=first,infeasible=True));continue
        prof={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in base.items()}
        prof['filtered_lower'][:,line]=support[0][:T];prof['filtered_upper'][:,line]=support[1][:T]
        prof['instantaneous_lower'][:,line]=support[0][T:];prof['instantaneous_upper'][:,line]=support[1][T:]
        cases.append(dict(first=first,profile=prof))
    return dict(status='complete',cover=cover,cases=cases,support_cells=estimate)

