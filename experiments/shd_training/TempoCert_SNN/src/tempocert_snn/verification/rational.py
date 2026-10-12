"""Tiny exact-real audit using rational representations of binary64 parameters.

This audit is deliberately slow and must never be used as the scalable bound.
"""
from fractions import Fraction as F
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule,EnumerationLimitReached


def rational_simulate(model,dense,target):
    weights=[[[F(float(w)) for w in row] for row in l.weight] for l in model.layers]
    biases=[[F(float(b)) for b in l.bias] for l in model.layers]
    us=[[F(0)]*l.out_features for l in model.layers]
    spikes=[[0]*l.out_features for l in model.layers]
    counts=[0]*model.layers[-1].out_features
    for x in dense:
        current=[F(float(v)) for v in x]
        for i,l in enumerate(model.layers):
            beta=F(l.beta);theta=F(l.theta)
            u=[beta*us[i][j]+sum((w*v for w,v in zip(row,current)),F(0))+biases[i][j]-theta*spikes[i][j]
               for j,row in enumerate(weights[i])]
            s=[int(v>=theta) for v in u]
            us[i]=u;spikes[i]=s;current=s
        counts=[a+b for a,b in zip(counts,current)]
    logits=[sum((F(float(w))*c for w,c in zip(row,counts)),F(float(b)))
            for row,b in zip(model.readout_weight,model.readout_bias)]
    margin=min(logits[target]-v for k,v in enumerate(logits) if k!=target)
    return counts,margin


def rational_exhaustive(model,stream,epsilon,target,limit=10000):
    lo=None;hi=None;minimum=None;n=0;complete=True
    try:
        for schedule in enumerate_legal_schedules(stream,epsilon,max_schedules=limit):
            counts,margin=rational_simulate(model,apply_schedule(stream,schedule,epsilon),target)
            n+=1;minimum=margin if minimum is None else min(minimum,margin)
            lo=counts if lo is None else [min(a,b) for a,b in zip(lo,counts)]
            hi=counts if hi is None else [max(a,b) for a,b in zip(hi,counts)]
    except EnumerationLimitReached:complete=False
    return dict(exhaustive=complete,schedules=n,minimum_margin=minimum,count_lower=lo,count_upper=hi)
