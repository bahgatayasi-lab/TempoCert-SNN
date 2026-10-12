"""Slope/growth diagnostics and independently audited evaluation portfolio."""
from fractions import Fraction
import numpy as np
import torch
from tempocert_snn.events import EventStream
from tempocert_snn.training.harness import numpy_snapshot,_labels
from tempocert_snn.bounds.capacity_affine import capacity_affine_bound
from tempocert_snn.bounds.torch_capacity_affine import torch_capacity_affine_margin
from tempocert_snn.bounds.prefix_correlation import prefix_correlation_bound
from tempocert_snn.verification.rational import rational_exhaustive

RELAXATIONS={'original':None,'cap1':1.,'cap025':.25}


def challenge_fixture():
    """Frozen horizon-10 extension, first introduced in Phase 3B.

    Six mirrored pairs; event counts match across labels. Same-label threat
    neighborhoods can overlap. This is a tiny temporal challenge, not iid data.
    """
    pairs=[(0,4),(1,6),(2,7),(3,8),(4,9),(0,9)]
    return [(EventStream.from_pairs(10,2,[(y,a),(1-y,b)]),y)
            for a,b in pairs for y in (0,1)]


def gradient_growth_probe(model,rows):
    snapshot=numpy_snapshot(model);records=[]
    params=tuple(model.parameters());hidden=tuple(p for l in model.layers for p in (l.weight,l.bias))
    for index,(s,y) in enumerate(rows):
        exact=rational_exhaustive(snapshot,s,1,y)
        if not exact['exhaustive']:raise RuntimeError('probe rational audit truncated')
        for name,cap in RELAXATIONS.items():
            b=capacity_affine_bound(snapshot,s,1,y,slope_cap=cap,diagnostics=True)
            if b['lower_margin'] is None or Fraction(b['lower_margin'])>exact['minimum_margin']:
                raise AssertionError('probe enclosure failure')
            t=torch_capacity_affine_margin(model,s,1,y,slope_cap=cap,diagnostics=True)
            loss=torch.nn.functional.softplus(-t['training_margin'])
            gradients=torch.autograd.grad(loss,params)
            if any(not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('probe gradient')
            hidden_ids={id(p) for p in hidden}
            norm=float(torch.sqrt(sum((g*g).sum() for g in gradients)))
            hn=float(torch.sqrt(sum((g*g).sum() for p,g in zip(params,gradients) if id(p) in hidden_ids)))
            trace=t['growth_trace']
            records.append(dict(index=index,label=y,relaxation=name,slope_cap=cap,
                outward_margin=b['lower_margin'],training_margin=float(t['training_margin'].detach()),
                proxy_loss=float(loss.detach()),gradient_norm=norm,hidden_gradient_norm=hn,
                exact_margin_fraction=str(exact['minimum_margin']),
                gap_to_exact=float(exact['minimum_margin']-Fraction(b['lower_margin'])),
                rational_schedules=exact['schedules'],audit_valid=True,
                maximum_slope=max(max(v['lower_slope_max'],v['upper_slope_max']) for v in trace),
                maximum_membrane_coefficient=max(v['membrane_coefficient_max'] for v in trace),
                maximum_membrane_width=max(v['membrane_support_width_max'] for v in trace),
                maximum_spike_coefficient=max(v['spike_coefficient_max'] for v in trace),
                torch_growth_trace=trace,outward_growth_trace=b['growth_trace']))
    return records


@torch.no_grad()
def conditioning_evaluation(model,rows,*,limit=10000):
    if not rows:raise ValueError('empty evaluation')
    snapshot=numpy_snapshot(model);records=[]
    for index,(s,y) in enumerate(rows):
        _labels(model,[y],1)
        exact=rational_exhaustive(snapshot,s,1,y,limit=limit)
        if not exact['exhaustive']:raise RuntimeError('rational audit truncated')
        bounds={name:capacity_affine_bound(snapshot,s,1,y,slope_cap=cap) for name,cap in RELAXATIONS.items()}
        bounds['prefix']=prefix_correlation_bound(snapshot,s,1,y,independent_work=20000,pair_work=20000,max_candidates=6)
        for name,b in bounds.items():
            if b['lower_margin'] is None:raise RuntimeError('bound unavailable')
            if Fraction(b['lower_margin'])>exact['minimum_margin']:raise AssertionError(f'{name} enclosure failure')
            if b['certified'] and exact['minimum_margin']<=0:raise AssertionError(f'{name} false certificate')
        r=dict(index=index,label=y,prediction=snapshot.simulate(s.to_dense()).predicted_class,
            exact_margin_fraction=str(exact['minimum_margin']),exact_robust=exact['minimum_margin']>0,
            schedules=exact['schedules'],prefix_incomplete_groups=bounds['prefix']['incomplete_group_calls'],
            portfolio_certified=any(b['certified'] for b in bounds.values()))
        for name,b in bounds.items():r[name+'_margin']=b['lower_margin'];r[name+'_certified']=b['certified']
        records.append(r)
    n=len(records)
    return dict(n=n,epsilon=1,clean_accuracy=sum(r['label']==r['prediction'] for r in records)/n,
        **{name+'_certified_accuracy':sum(r[name+'_certified'] for r in records)/n for name in list(RELAXATIONS)+['prefix','portfolio']},
        exact_robust_accuracy=sum(r['exact_robust'] for r in records)/n,audit_complete=True,
        audit_schedules=sum(r['schedules'] for r in records),enclosure_violations=0,false_positive_certificates=0,rows=records)
