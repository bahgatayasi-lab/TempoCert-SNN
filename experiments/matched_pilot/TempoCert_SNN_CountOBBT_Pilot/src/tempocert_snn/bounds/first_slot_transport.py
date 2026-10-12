"""Complete first-occupied-slot cover with capacity-aware polynomial supports."""
import math
import numpy as np
from .polynomial_transport import (down,up,scale,add,sub,linear,transport_profiles,
                                  ordered_support,_count_envelope)


def conditioned_support(times,horizon,epsilon,cost_lo,cost_hi,first):
    """Ordered interval matching, with first occupied slot fixed.

    For uniform windows uncrossing covers every legal raster. Conditioning is
    on occupied rank, not a labelled packet which might cross another packet.
    Infeasibility is detected using integer reachability, independent of costs.
    """
    times=sorted(times);slots=np.arange(horizon)
    if not times:raise ValueError('cannot condition an empty line')
    low=np.zeros_like(cost_lo);high=np.zeros_like(cost_hi);reachable=np.ones(horizon,dtype=bool)
    for i,t in enumerate(times):
        a=max(0,t-epsilon);b=min(horizon-1,t+epsilon)
        allowed=(slots>=a)&(slots<=b)
        if i==0:allowed &= slots==first
        pl=np.concatenate((np.zeros((len(low),1)) if i==0 else np.full((len(low),1),np.inf),low[:,:-1]),axis=1)
        ph=np.concatenate((np.zeros((len(high),1)) if i==0 else np.full((len(high),1),-np.inf),high[:,:-1]),axis=1)
        prior=np.ones(horizon,dtype=bool) if i==0 else np.concatenate(([False],reachable[:-1]))
        reachable=np.maximum.accumulate(allowed & prior)
        low=np.minimum.accumulate(np.where(allowed & np.isfinite(pl),down(pl+cost_lo),np.inf),axis=1)
        high=np.maximum.accumulate(np.where(allowed & np.isfinite(ph),up(ph+cost_hi),-np.inf),axis=1)
    if not reachable[-1]:return None
    if not np.isfinite(low[:,-1]).all() or not np.isfinite(high[:,-1]).all():raise FloatingPointError('nonfinite conditioned support')
    return low[:,-1],high[:,-1]


def first_slot_profiles(stream,epsilon,beta,line=0,max_cases=3,max_support_cells=100000000):
    if type(epsilon) is not int or epsilon<0 or type(line) is not int or not 0<=line<stream.n_lines:raise ValueError('conditioning parameters')
    if type(max_cases) is not int or max_cases<1 or type(max_support_cells) is not int or max_support_cells<1:raise ValueError('budgets')
    if not math.isfinite(beta) or not 0<=beta<=1:raise ValueError('beta')
    times=sorted(e.time for e in stream.events if e.line==line);T=stream.horizon
    cover=list(range(max(0,times[0]-epsilon),min(T-1,times[0]+epsilon)+1)) if times else [None]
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
        support=conditioned_support(times,T,epsilon,cl,ch,first)
        if support is None:cases.append(dict(first=first,infeasible=True));continue
        prof={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in base.items()}
        prof['filtered_lower'][:,line]=support[0][:T];prof['filtered_upper'][:,line]=support[1][:T]
        prof['instantaneous_lower'][:,line]=support[0][T:];prof['instantaneous_upper'][:,line]=support[1][T:]
        cases.append(dict(first=first,profile=prof))
    return dict(status='complete',cover=cover,cases=cases,support_cells=estimate)


def interval_margin(model,lows,highs,target):
    values=[]
    for other in range(model.n_classes):
        if other==target:continue
        acc=sub((model.readout_bias[target],)*2,(model.readout_bias[other],)*2)
        for j,(lo,hi) in enumerate(zip(lows,highs)):
            d=sub((model.readout_weight[target,j],)*2,(model.readout_weight[other,j],)*2)
            acc=add(acc,(min(scale(d,lo)[0],scale(d,hi)[0]),max(scale(d,lo)[1],scale(d,hi)[1])))
        values.append(float(acc[0]))
    ans=min(values)
    if not math.isfinite(ans):raise FloatingPointError('nonfinite margin')
    return ans


def first_slot_bound(model,profiles,base_low,base_high,target,*,fallback_lower,
                     max_count_cells=10000000,guard=1e-9):
    if len(model.layers)!=1 or len(base_low)!=model.layers[0].out_features or len(base_high)!=len(base_low):raise ValueError('model/count shape')
    if type(target) is not int or not 0<=target<model.n_classes or not math.isfinite(fallback_lower):raise ValueError('target/fallback')
    if type(max_count_cells) is not int or max_count_cells<1 or not math.isfinite(guard) or guard<=0:raise ValueError('budgets/guard')
    result=dict(status='fallback',lower_margin=float(fallback_lower),certified=fallback_lower>guard,cases=[],count_states_processed=0,support_cells=profiles['support_cells'])
    if profiles['status']!='complete':result['reason']='profile resource limit';return result
    l=model.layers[0];H=l.out_features;cases=[];work=0
    for case in profiles['cases']:
        if case.get('infeasible'):cases.append(dict(first=case['first'],status='infeasible'));continue
        p=case['profile'];T=len(p['filtered_lower'])
        if H*(T+1)*(T+2)>max_count_cells:result['reason']='count resource limit';return result
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                fl,fh=linear(l.weight,np.zeros(H),p['filtered_lower'],p['filtered_upper']);bl=np.zeros(H);bh=bl.copy()
                for t in range(T):
                    bl,bh=add(scale((bl,bh),l.beta),(l.bias,l.bias));fl[t],fh[t]=add((fl[t],fh[t]),(bl,bh))
                dl,dh=linear(l.weight,l.bias,p['instantaneous_lower'],p['instantaneous_upper']);lows=[];highs=[];cw=0
                for j in range(H):
                    lo,hi,w,_=_count_envelope(fl[:,j],fh[:,j],dl[:,j],dh[:,j],l.beta,l.theta)
                    lo=max(lo,base_low[j]);hi=min(hi,base_high[j])
                    if lo>hi:raise FloatingPointError('inconsistent count intersection')
                    lows.append(int(lo));highs.append(int(hi));cw+=w
                margin=interval_margin(model,lows,highs,target)
            cases.append(dict(first=case['first'],status='complete',count_lower=lows,count_upper=highs,lower_margin=margin,count_states_processed=cw));work+=cw
        except FloatingPointError as error:
            result.update(reason=str(error),cases=cases,count_states_processed=work);return result
    completed=[c for c in cases if c['status']=='complete']
    if not completed:raise AssertionError('identity must belong to a feasible case')
    lower=max(float(fallback_lower),min(c['lower_margin'] for c in completed))
    return dict(status='complete',lower_margin=lower,certified=lower>guard,cases=cases,count_states_processed=work,support_cells=profiles['support_cells'],arithmetic='outward rounded exact-real binary64 parameters')
