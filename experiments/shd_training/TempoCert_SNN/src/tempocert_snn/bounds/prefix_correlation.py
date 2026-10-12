"""Bounded input-prefix and neuron-pair correlation refinement.

At most two input lines and two neurons are tracked jointly. Sorted prefixes
represent occupied rasters under the unchanged uniform-window threat. The
constant-width method is polynomial in event count/horizon; tracking all lines
would not have that guarantee. All certificate arithmetic is outward rounded.
"""
import itertools
import math
import numpy as np
from tempocert_snn.bounds.polynomial_transport import add,sub,scale,down,linear,polynomial_transport_bound
from tempocert_snn.bounds.disjunctive_pair_refinement import optimal_disjoint_pairs


class PrefixBudget(Exception):pass


def _count_contribution(model,neurons,counts,target,other):
    result=(0.,0.)
    for j,c in zip(neurons,counts):
        d=sub((model.readout_weight[target,j],)*2,(model.readout_weight[other,j],)*2)
        result=add(result,scale(d,c))
    return float(result[0])


def _single_contributions(model,lo,hi,target):
    other=1-target
    return [min(_count_contribution(model,[j],[lo[j]],target,other),
                _count_contribution(model,[j],[hi[j]],target,other)) for j in range(len(lo))]


def _partition_margin(model,target,singles,pairs):
    # Pair selection may be heuristic; certificate arithmetic is not.
    result=sub((model.readout_bias[target],)*2,(model.readout_bias[1-target],)*2)[0]
    used=set()
    for g,value in pairs:
        if used.intersection(g):raise ValueError('overlapping pairs')
        used.update(g);result=down(result+value)
    for j,value in enumerate(singles):
        if j not in used:result=down(result+value)
    return float(result)


def select_lines(model,stream):
    spread=np.ptp(model.readout_weight,axis=0)
    importance=np.abs(model.layers[0].weight).T@spread
    counts=np.bincount([e.line for e in stream.events],minlength=stream.n_lines)
    # Ordering is a deterministic heuristic only; it does not enter arithmetic.
    return sorted(range(stream.n_lines),key=lambda l:(-float(importance[l]*counts[l]),l))[:2]


def prefix_group_bound(model,stream,epsilon,target,neurons,tracked_lines,*,boxes_per_key=1,
                       max_work=100000,max_boxes=10000):
    """Return a grouped count contribution, or no bound if unfinished."""
    if len(model.layers)!=1 or stream.n_lines!=model.input_features:raise ValueError('single layer/input dimensions')
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    if type(target) is not int or not 0<=target<model.n_classes:raise ValueError('target')
    if not 1<=len(neurons)<=2 or len(set(neurons))!=len(neurons) or any(type(j) is not int or not 0<=j<model.layers[0].out_features for j in neurons):raise ValueError('one or two distinct neurons')
    if len(tracked_lines)>2 or len(set(tracked_lines))!=len(tracked_lines) or any(type(l) is not int or not 0<=l<stream.n_lines for l in tracked_lines):raise ValueError('at most two distinct input lines')
    if type(boxes_per_key) is not int or not 1<=boxes_per_key<=4:raise ValueError('box cap')
    if any(type(v) is not int or v<1 for v in (max_work,max_boxes)):raise ValueError('resource limits')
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
                    for index,tt in zip(prefix,times):
                        if index==len(tt):options.append([0]);continue
                        earliest=max(0,tt[index]-epsilon);latest=min(T-1,tt[index]+epsilon)
                        opts=[]
                        if t<latest:opts.append(0)
                        if earliest<=t<=latest:opts.append(1)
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


def prefix_correlation_bound(model,stream,epsilon,target=None,*,independent_work=200000,pair_work=200000,
                             max_boxes=10000,max_candidates=8,guard=1e-9,progress=None):
    """Retain a completed Phase 2A bound when any refinement is inconclusive."""
    if model.n_classes!=2:raise ValueError('Phase 2B pair selection requires binary outputs')
    if any(type(v) is not int or v<1 for v in (independent_work,pair_work,max_boxes,max_candidates)) or max_candidates>12:raise ValueError('resource limits')
    base=polynomial_transport_bound(model,stream,epsilon,target,guard=guard)
    if base['status']!='complete':return dict(status='base_incomplete',lower_margin=None,certified=False,base=base)
    if progress is not None:progress(dict(status='base_only',lower_margin=base['lower_margin'],certified=base['certified'],base_margin=base['lower_margin']))
    target=base['target_class'];tracked=select_lines(model,stream)
    lo=base['count_lower'].copy();hi=base['count_upper'].copy();N=len(lo)
    order=sorted(range(N),key=lambda j:(-abs(float(model.readout_weight[target,j]-model.readout_weight[1-target,j]))*(hi[j]-lo[j]),j))
    single_records=[];spent=0
    for cap in (1,4):
        for j in order:
            if lo[j]==hi[j]:continue
            if spent>=independent_work:break
            r=prefix_group_bound(model,stream,epsilon,target,[j],tracked,boxes_per_key=cap,max_work=independent_work-spent,max_boxes=max_boxes)
            spent+=r['work']
            single_records.append(dict(neuron=j,cap=cap,**{k:v for k,v in r.items() if k!='count_vectors'}))
            if r['status']=='complete':
                lo[j]=max(lo[j],r['count_lower'][0]);hi[j]=min(hi[j],r['count_upper'][0])
                if lo[j]>hi[j]:raise AssertionError('inconsistent sound count intervals')
    singles=_single_contributions(model,lo,hi,target)
    independent=max(base['lower_margin'],_partition_margin(model,target,singles,[]))
    if progress is not None:progress(dict(status='independent_only',lower_margin=independent,certified=independent>guard,base_margin=base['lower_margin'],independent_margin=independent,independent_work=spent))
    variables=[j for j in order if lo[j]<hi[j]]
    candidates=sorted(variables,key=lambda j:(-abs(float(model.readout_weight[target,j]-model.readout_weight[1-target,j]))*(hi[j]-lo[j]),j))[:max_candidates]
    records=[];pair_values={};gains={};spent_pair=0;stages=[]
    for cap in (1,4):
        for g in itertools.combinations(candidates,2):
            if spent_pair>=pair_work:break
            r=prefix_group_bound(model,stream,epsilon,target,list(g),tracked,boxes_per_key=cap,max_work=pair_work-spent_pair,max_boxes=max_boxes)
            spent_pair+=r['work'];key=tuple(sorted(g))
            records.append(dict(neurons=list(g),cap=cap,**{k:v for k,v in r.items() if k!='count_vectors'}))
            if r['status']=='complete':
                value=r['lower_contributions'][0]
                pair_values[key]=max(pair_values.get(key,-math.inf),value)
                # Approximate gain is used ONLY for selecting disjoint pairs.
                gains[key]=max(0.,pair_values[key]-sum(singles[j] for j in key))
        choice=optimal_disjoint_pairs(candidates,gains)
        chosen=[(tuple(g),pair_values[tuple(g)]) for g in choice['pairs']]
        value=max(independent,_partition_margin(model,target,singles,chosen))
        stages.append(dict(cap=cap,lower_margin=value,pairs=choice['pairs'],work=spent_pair))
    final=max([base['lower_margin'],independent]+[s['lower_margin'] for s in stages])
    return dict(status='complete_bound',lower_margin=final,certified=final>guard,base_margin=base['lower_margin'],
                independent_margin=independent,tracked_lines=tracked,count_lower=lo,count_upper=hi,
                independent_work=spent,pair_work=spent_pair,single_records=single_records,pair_records=records,stages=stages,
                candidate_neurons=candidates,refinement_budget_exhausted=(spent>=independent_work or spent_pair>=pair_work),
                incomplete_group_calls=sum(r['status']!='complete' for r in single_records+records),
                arithmetic=base['arithmetic'])
