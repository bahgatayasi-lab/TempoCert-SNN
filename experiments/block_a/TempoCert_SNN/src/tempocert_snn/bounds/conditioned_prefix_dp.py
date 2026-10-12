"""Phase 3I: shared first-emission conditioning of the fixed-width extension of the Phase 2B outward prefix DP.

The transition, threshold branch and enclosure merge rules are unchanged.
Track at most four neurons and two input lines. This preserves constant width;
resource exhaustion produces no new bound. No oracle feature sets are inputs.
"""
import itertools, math
import numpy as np
from tempocert_snn.bounds.polynomial_transport import add,sub,scale,linear
from tempocert_snn.bounds.prefix_correlation import PrefixBudget,_count_contribution

def conditioned_prefix_group_bound(model,stream,epsilon,target,neurons,tracked_lines,*,boxes_per_key=1,
                       max_work=100000,max_boxes=10000,first_times=None):
    """Return a grouped count contribution, or no bound if unfinished."""
    if len(model.layers)!=1 or stream.n_lines!=model.input_features:raise ValueError('single layer/input dimensions')
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    if type(target) is not int or not 0<=target<model.n_classes:raise ValueError('target')
    if not 1<=len(neurons)<=4 or len(set(neurons))!=len(neurons) or any(type(j) is not int or not 0<=j<model.layers[0].out_features for j in neurons):raise ValueError('one to four distinct neurons')
    if len(tracked_lines)>2 or len(set(tracked_lines))!=len(tracked_lines) or any(type(l) is not int or not 0<=l<stream.n_lines for l in tracked_lines):raise ValueError('at most two distinct input lines')
    if type(boxes_per_key) is not int or not 1<=boxes_per_key<=4:raise ValueError('box cap')
    if any(type(v) is not int or v<1 for v in (max_work,max_boxes)):raise ValueError('resource limits')
    first_times={} if first_times is None else dict(first_times)
    for line,slot in first_times.items():
        tt=sorted(e.time for e in stream.events if e.line==line)
        if type(line) is not int or line not in tracked_lines or not tt or type(slot) is not int or not max(0,tt[0]-epsilon)<=slot<=min(stream.horizon-1,tt[0]+epsilon):raise ValueError('invalid first-emission condition')
    T=stream.horizon;layer=model.layers[0];g=list(neurons);k=len(tracked_lines);n=len(g)
    W=layer.weight[g];bias=layer.bias[g];beta=layer.beta;theta=layer.theta
    times=[sorted(e.time for e in stream.events if e.line==l) for l in tracked_lines]
    lengths=tuple(map(len,times));binlo=np.zeros((T,stream.n_lines));binhi=binlo.copy()
    for e in stream.events:
        if e.line in tracked_lines:continue
        a=max(0,e.time-epsilon);b=min(T-1,e.time+epsilon)
        binhi[a:b+1,e.line]=1.
        if a==b:binlo[a,e.line]=1.
    work=0;peak=1;merges=0
    def tick():
        nonlocal work
        if work>=max_work:raise PrefixBudget('max_work')
        work+=1
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            drive_lo,drive_hi=linear(W,bias,binlo,binhi)
            zero=(0,)*n
            states={((0,)*k,zero,zero):[(np.zeros(n),np.zeros(n))]}
            for t in range(T):
                cache={};nxt={};live=0
                def choices(prefix):
                    if prefix in cache:return cache[prefix]
                    options=[]
                    for line,index,tt in zip(tracked_lines,prefix,times):
                        if index==len(tt):options.append([0]);continue
                        earliest=max(0,tt[index]-epsilon);latest=min(T-1,tt[index]+epsilon)
                        opts=[]
                        if t<latest:opts.append(0)
                        if earliest<=t<=latest:opts.append(1)
                        if index==0 and line in first_times:
                            forced=first_times[line]
                            opts=[b for b in opts if (b==1 and t==forced) or (b==0 and t<forced)]
                        options.append(opts)
                    result=[]
                    for bits in itertools.product(*options):
                        tick();new=tuple(i+b for i,b in zip(prefix,bits))
                        if any(length-i>T-1-t for length,i in zip(lengths,new)):continue
                        dl=drive_lo[t].copy();du=drive_hi[t].copy()
                        for line,bit in zip(tracked_lines,bits):
                            if bit:dl,du=add((dl,du),(W[:,line],W[:,line]))
                        result.append((new,dl,du))
                    cache[prefix]=result;return result
                for (prefix,counts,previous),boxes in states.items():
                    for lo,hi in boxes:
                        for new,dl,du in choices(prefix):
                            tick()
                            reset=theta*np.array(previous,dtype=float) # multiplication by 0/1 is exact
                            l,u=sub(add(scale((lo,hi),beta),(dl,du)),(reset,reset))
                            if not np.isfinite(l).all() or not np.isfinite(u).all():raise FloatingPointError('nonfinite state')
                            branches=[]
                            for j in range(n):
                                opts=[]
                                if l[j]<theta:opts.append((0,l[j],min(u[j],theta)))
                                if u[j]>=theta:opts.append((1,max(l[j],theta),u[j]))
                                branches.append(opts)
                            for branch in itertools.product(*branches):
                                tick();sp=tuple(b[0] for b in branch)
                                key=(new,tuple(c+s for c,s in zip(counts,sp)),sp)
                                lower=np.array([b[1] for b in branch]);upper=np.array([b[2] for b in branch])
                                bucket=nxt.setdefault(key,[])
                                if any(np.array_equal(lower,a) and np.array_equal(upper,b) for a,b in bucket):continue
                                bucket.append((lower,upper));live+=1
                                if len(bucket)>boxes_per_key:
                                    i,j=min(itertools.combinations(range(len(bucket)),2),key=lambda ij:(float(np.sum(np.maximum(bucket[ij[0]][1],bucket[ij[1]][1])-np.minimum(bucket[ij[0]][0],bucket[ij[1]][0]))),ij))
                                    bucket[i]=(np.minimum(bucket[i][0],bucket[j][0]),np.maximum(bucket[i][1],bucket[j][1]))
                                    bucket.pop(j);live-=1;merges+=1
                                peak=max(peak,live)
                                if live>max_boxes:raise PrefixBudget('max_boxes')
                states=nxt
                if not states:raise FloatingPointError('empty state enclosure')
            C=sorted({c for (prefix,c,sp) in states if prefix==lengths})
            if not C:raise FloatingPointError('no completed prefix')
            competitors=[c for c in range(model.n_classes) if c!=target]
            contributions=[min(_count_contribution(model,g,c,target,other) for c in C) for other in competitors]
            if not all(math.isfinite(v) for v in contributions):raise FloatingPointError('nonfinite contribution')
    except PrefixBudget as e:
        return dict(status='budget_exhausted',reason=str(e),lower_contributions=None,work=work,peak_boxes=peak)
    except FloatingPointError as e:
        return dict(status='numerical_failure',reason=str(e),lower_contributions=None,work=work,peak_boxes=peak)
    return dict(status='complete',lower_contributions=contributions,count_lower=np.min(C,axis=0).tolist(),
                count_upper=np.max(C,axis=0).tolist(),count_vectors=C,work=work,peak_boxes=peak,merges=merges)

