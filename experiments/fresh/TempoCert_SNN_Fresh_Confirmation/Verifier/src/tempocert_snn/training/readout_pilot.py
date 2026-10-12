"""Frozen-feature linear-head training; no surrogate or hidden gradient."""
from fractions import Fraction
import numpy as np
import torch
from tempocert_snn.events import EventStream
from tempocert_snn.training.harness import numpy_snapshot
from tempocert_snn.bounds.cached_readout import hidden_fingerprint,torch_cached_readout_margin,cached_readout_bound
from tempocert_snn.bounds.prefix_correlation import prefix_correlation_bound
from tempocert_snn.verification.rational import rational_exhaustive


def readout_challenge():
    # Gap three is the smallest order-preserving gap at epsilon one. This
    # endpoint is frozen before evaluation and was not used in Phase 3B.
    return [(EventStream.from_pairs(9,2,[(y,a),(1-y,a+3)]),y) for a in range(6) for y in (0,1)]


def freeze_hidden(model):
    for l in model.layers:
        for p in l.parameters():p.requires_grad_(False)
    return model


def clean_features(model,rows):
    reference=numpy_snapshot(model)
    return model.readout_weight.new_tensor(np.stack([reference.simulate(s.to_dense()).spike_counts for s,y in rows]))


def readout_epoch(model,rows,caches,features,opt,gen,*,mode=None,weight=0.,batch_size=6):
    if not rows or len(rows)!=len(caches) or len(rows)!=len(features):raise ValueError('row/cache/features alignment')
    if not np.isfinite(weight) or not 0<=weight<=1 or type(batch_size) is not int or batch_size<1:raise ValueError('objective budget')
    if mode not in (None,'interval','prefix') or (mode is None and weight):raise ValueError('bound mode')
    fingerprint=hidden_fingerprint(model);order=torch.randperm(len(rows),generator=gen).tolist()
    sums=dict(loss=0.,clean_loss=0.,readout_proxy_loss=0.,weight=0.,gradient_norm=0.)
    for start in range(0,len(order),batch_size):
        ids=order[start:start+batch_size];labels=torch.tensor([rows[i][1] for i in ids],dtype=torch.long)
        logits=features[ids]@model.readout_weight.T+model.readout_bias
        ce=torch.nn.functional.cross_entropy(logits,labels)
        proxy=ce.new_zeros(())
        if weight:
            margins=[torch_cached_readout_margin(model,caches[i],int(rows[i][1]),mode=mode)['training_margin'] for i in ids]
            proxy=torch.nn.functional.softplus(-torch.stack(margins)).mean()
        loss=(1-weight)*ce+weight*proxy
        if not bool(torch.isfinite(loss)):raise FloatingPointError('objective')
        opt.zero_grad(set_to_none=True);loss.backward()
        if any(p.grad is not None for l in model.layers for p in l.parameters()):raise AssertionError('hidden gradient')
        norm=torch.nn.utils.clip_grad_norm_([model.readout_weight,model.readout_bias],5.,error_if_nonfinite=True)
        opt.step()
        if any(not bool(torch.isfinite(p).all()) for p in [model.readout_weight,model.readout_bias]):raise FloatingPointError('readout parameters')
        values=dict(loss=float(loss.detach()),clean_loss=float(ce.detach()),readout_proxy_loss=float(proxy.detach()),weight=weight,gradient_norm=float(norm))
        for k,v in values.items():sums[k]+=v*len(ids)
    if hidden_fingerprint(model)!=fingerprint:raise AssertionError('frozen features changed')
    return {k:v/len(rows) for k,v in sums.items()}


@torch.no_grad()
def evaluate_readout(model,rows,caches,*,limit=10000):
    if not rows or len(rows)!=len(caches):raise ValueError('evaluation alignment')
    reference=numpy_snapshot(model);records=[]
    for index,((s,y),cache) in enumerate(zip(rows,caches)):
        if cache.epsilon!=1 or cache.horizon!=s.horizon or cache.n_lines!=s.n_lines or cache.events!=tuple((e.line,e.time) for e in s.events):
            raise ValueError('cache/stream mismatch')
        bounds={mode:cached_readout_bound(reference,cache,y,mode=mode) for mode in ('interval','prefix')}
        bounds['online_prefix']=prefix_correlation_bound(reference,s,1,y,independent_work=20000,pair_work=20000,max_candidates=6)
        exact=rational_exhaustive(reference,s,1,y,limit=limit)
        if not exact['exhaustive']:raise RuntimeError('rational audit truncated')
        for name,b in bounds.items():
            if b['lower_margin'] is None:raise RuntimeError('certificate unavailable')
            if Fraction(b['lower_margin'])>exact['minimum_margin']:raise AssertionError(f'{name} enclosure violation')
            if b['certified'] and exact['minimum_margin']<=0:raise AssertionError(f'{name} false certificate')
        r=dict(index=index,label=y,prediction=reference.simulate(s.to_dense()).predicted_class,
            exact_margin_fraction=str(exact['minimum_margin']),exact_robust=exact['minimum_margin']>0,
            schedules=exact['schedules'],portfolio_certified=any(b['certified'] for b in bounds.values()),
            cache_fallback_groups=cache.fallback_groups)
        for name,b in bounds.items():r[name+'_margin']=b['lower_margin'];r[name+'_certified']=b['certified']
        records.append(r)
    n=len(records)
    return dict(n=n,epsilon=1,clean_accuracy=sum(r['prediction']==r['label'] for r in records)/n,
        **{name+'_certified_accuracy':sum(r[name+'_certified'] for r in records)/n for name in ['interval','prefix','online_prefix','portfolio']},
        exact_robust_accuracy=sum(r['exact_robust'] for r in records)/n,audit_complete=True,
        audit_schedules=sum(r['schedules'] for r in records),enclosure_violations=0,false_positive_certificates=0,rows=records)
