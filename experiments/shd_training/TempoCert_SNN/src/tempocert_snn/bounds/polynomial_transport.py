"""Outward-rounded transport supports and count/reset envelopes.

Single-layer, arbitrary class count. No event masks or schedule enumeration.
The numerical target is real LIF dynamics on exactly represented float64
parameters, not a claim that every float64 simulation makes the same spikes.
"""
import math
import numpy as np
from tempocert_snn.models.lif import SoftResetLIFClassifier


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def add(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def sub(a, b):
    return down(a[0] - b[1]), up(a[1] - b[0])


def scale(a, v):
    if v == 0:
        return np.zeros_like(a[0]), np.zeros_like(a[1])
    return (down(a[0]*v), up(a[1]*v)) if v > 0 else (down(a[1]*v), up(a[0]*v))


def divide_positive(a, v):
    return down(a[0]/v), up(a[1]/v)


def linear(weight, bias, lo, hi):
    """Sequential interval dot products; no BLAS reduction assumptions."""
    lower = np.broadcast_to(bias, (lo.shape[0], len(bias))).copy()
    upper = lower.copy()
    for line in range(weight.shape[1]):
        w = weight[:, line]
        a = lo[:, line, None] * w
        b = hi[:, line, None] * w
        lower = down(lower + down(np.minimum(a, b)))
        upper = up(upper + up(np.maximum(a, b)))
    return lower, upper


def ordered_support(times, horizon, epsilon, cost_lo, cost_hi):
    """Extrema over occupied slots, using uncrossing for uniform windows.

    Each row is a slot-cost objective. O(events * objectives * horizon).
    Every valid occupied raster has a sorted feasible event-to-slot matching;
    no order restriction is added to the threat model.
    """
    times = sorted(times)
    low = np.zeros_like(cost_lo)
    high = np.zeros_like(cost_hi)
    slots = np.arange(horizon)
    for index,t in enumerate(times):
        # Previous assignments end strictly before the new slot.
        prev_lo = np.concatenate((np.zeros((len(low),1)),low[:,:-1]),axis=1) if index == 0 else np.concatenate((np.full((len(low),1),np.inf),low[:,:-1]),axis=1)
        prev_hi = np.concatenate((np.zeros((len(high),1)),high[:,:-1]),axis=1) if index == 0 else np.concatenate((np.full((len(high),1),-np.inf),high[:,:-1]),axis=1)
        possible = (slots >= max(0,t-epsilon)) & (slots <= min(horizon-1,t+epsilon))
        # Do not nextafter infeasible infinities into finite sentinels.
        cand_lo = np.where(np.isfinite(prev_lo),down(prev_lo + cost_lo),np.inf)
        cand_hi = np.where(np.isfinite(prev_hi),up(prev_hi + cost_hi),-np.inf)
        low = np.minimum.accumulate(np.where(possible,cand_lo,np.inf),axis=1)
        high = np.maximum.accumulate(np.where(possible,cand_hi,-np.inf),axis=1)
    return low[:,-1], high[:,-1]


def transport_profiles(stream, epsilon, beta):
    """Capacity-aware discounted-input and instantaneous-input supports."""
    T = stream.horizon
    powers_lo=np.ones(T);powers_hi=np.ones(T)
    for k in range(1,T):
        powers_lo[k],powers_hi[k]=scale((powers_lo[k-1],powers_hi[k-1]),beta)
    discount_lo=np.zeros((T,T));discount_hi=discount_lo.copy()
    for t in range(T):
        discount_lo[t,:t+1]=powers_lo[t::-1]
        discount_hi[t,:t+1]=powers_hi[t::-1]
    cost_lo=np.concatenate((discount_lo,np.eye(T)))
    cost_hi=np.concatenate((discount_hi,np.eye(T)))
    lower=np.zeros((2*T,stream.n_lines));upper=lower.copy()
    line_times=[[] for _ in range(stream.n_lines)]
    for e in stream.events:line_times[e.line].append(e.time)
    for line,times in enumerate(line_times):
        if times:
            lower[:,line],upper[:,line]=ordered_support(times,T,epsilon,cost_lo,cost_hi)
    return dict(filtered_lower=lower[:T],filtered_upper=upper[:T],
                instantaneous_lower=lower[T:],instantaneous_upper=upper[T:],
                support_cells=2*len(stream.events)*T*T)


def _merge(states,key,box):
    if key in states:
        old=states[key]
        states[key]=(min(old[0],box[0]),max(old[1],box[1]),
                     min(old[2],box[2]),max(old[3],box[3]))
    else:
        states[key]=box


def _count_envelope(filtered_lo,filtered_hi,drive_lo,drive_hi,beta,theta):
    # Key: total count and preceding spike. Box: membrane, reset trace.
    states={(0,0):(0.,0.,0.,0.)};work=0;peak=1
    for t in range(len(filtered_lo)):
        nxt={}
        for (count,previous),(ul,uu,rl,ru) in states.items():
            work+=1
            r=add(scale((rl,ru),beta),(float(previous),float(previous)))
            # True reset trace is nonnegative.
            r=(max(0.,r[0]),max(0.,r[1]))
            unrolled=sub((filtered_lo[t],filtered_hi[t]),scale(r,theta))
            recurrent=sub(add(scale((ul,uu),beta),(drive_lo[t],drive_hi[t])),(theta*previous,theta*previous))
            u=(max(unrolled[0],recurrent[0]),min(unrolled[1],recurrent[1]))
            if not all(math.isfinite(float(v)) for v in (*r,*u)):
                raise FloatingPointError('nonfinite interval')
            if u[0]>u[1]:continue
            if u[0]<theta:
                # Off implies R > (A-theta)/theta; retain a closed outer set.
                needed=divide_positive(sub((filtered_lo[t],filtered_hi[t]),(theta,theta)),theta)[0]
                off_r=(max(r[0],needed),r[1])
                if off_r[0]<=off_r[1]:
                    _merge(nxt,(count,0),(u[0],min(u[1],theta),*off_r))
            if u[1]>=theta:
                # On implies R <= (A-theta)/theta.
                allowed=divide_positive(sub((filtered_lo[t],filtered_hi[t]),(theta,theta)),theta)[1]
                on_r=(r[0],min(r[1],allowed))
                if on_r[0]<=on_r[1]:
                    _merge(nxt,(count+1,1),(max(u[0],theta),u[1],*on_r))
        if not nxt:
            raise FloatingPointError('empty enclosure: investigate arithmetic or implementation')
        states=nxt;peak=max(peak,len(states))
    counts=[c for c,previous in states]
    return min(counts),max(counts),work,peak


def polynomial_transport_bound(model,stream,epsilon,target_class=None,*,guard=1e-9,
                               max_support_cells=100000000,max_count_cells=10000000):
    """Polynomial enclosure, with explicit preflight resource limits.

    Complexity: O(E*T^2 + T*L*H + H*T^2); memory O(T^2 + T*(L+H)).
    These operation estimates are not byte-memory or wall-clock guarantees.
    """
    if not isinstance(model,SoftResetLIFClassifier) or len(model.layers)!=1:
        raise ValueError('Phase 2A supports one NumPy LIF layer')
    if stream.n_lines!=model.input_features:raise ValueError('input dimension')
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    if not math.isfinite(guard) or guard<=0:raise ValueError('guard')
    if any(type(v) is not int or v<1 for v in (max_support_cells,max_count_cells)):
        raise ValueError('resource limits')
    if target_class is None:target_class=model.simulate(stream.to_dense()).predicted_class
    if type(target_class) is not int or not 0<=target_class<model.n_classes:raise ValueError('target')
    T=stream.horizon;E=len(stream.events);layer=model.layers[0];H=layer.out_features
    estimate=2*E*T*T;count_estimate=H*(T+1)*(T+2)
    if estimate>max_support_cells or count_estimate>max_count_cells:
        return dict(status='resource_limit',lower_margin=None,certified=False,
                    support_cells=estimate,count_cells_upper=count_estimate)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            profile=transport_profiles(stream,epsilon,layer.beta)
            filtered_lo,filtered_hi=linear(layer.weight,np.zeros(H),profile['filtered_lower'],profile['filtered_upper'])
            bl=np.zeros(H);bu=bl.copy()
            for t in range(T):
                bl,bu=add(scale((bl,bu),layer.beta),(layer.bias,layer.bias))
                filtered_lo[t],filtered_hi[t]=add((filtered_lo[t],filtered_hi[t]),(bl,bu))
            drive_lo,drive_hi=linear(layer.weight,layer.bias,profile['instantaneous_lower'],profile['instantaneous_upper'])
            lows=[];highs=[];work=0;peak=0
            for j in range(H):
                l,h,w,p=_count_envelope(filtered_lo[:,j],filtered_hi[:,j],drive_lo[:,j],drive_hi[:,j],layer.beta,layer.theta)
                lows.append(l);highs.append(h);work+=w;peak=max(peak,p)
            margins=[]
            for k in range(model.n_classes):
                if k==target_class:continue
                accum=sub((model.readout_bias[target_class],)*2,(model.readout_bias[k],)*2)
                for j,(lo,hi) in enumerate(zip(lows,highs)):
                    d=sub((model.readout_weight[target_class,j],)*2,(model.readout_weight[k,j],)*2)
                    # Integer counts are nonnegative. Both endpoint products are enclosed.
                    lower=min(scale(d,lo)[0],scale(d,hi)[0])
                    upper=max(scale(d,lo)[1],scale(d,hi)[1])
                    accum=add(accum,(lower,upper))
                margins.append(float(accum[0]))
            lower=min(margins)
            if not math.isfinite(lower):raise FloatingPointError('nonfinite margin')
    except FloatingPointError as error:
        return dict(status='numerical_failure',reason=str(error),lower_margin=None,certified=False)
    return dict(status='complete',lower_margin=lower,certified=lower>guard,target_class=target_class,
                count_lower=lows,count_upper=highs,pairwise_lower_margins=margins,
                support_cells=estimate,count_states_processed=work,peak_count_states=peak,
                arithmetic='outward-rounded binary64 operations for exact-real parameter semantics')
