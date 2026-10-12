"""Controlled tiny training pilot; true labels and separate verified evaluation."""
import itertools
from fractions import Fraction
import numpy as np
import torch
from torch.nn import functional as F
from tempocert_snn.events import EventStream
from tempocert_snn.training.harness import batch_logits, numpy_snapshot, _labels
from tempocert_snn.training.diagnostics import representation_report
from tempocert_snn.bounds.torch_capacity_affine import torch_capacity_affine_margin
from tempocert_snn.bounds.capacity_affine import capacity_affine_bound
from tempocert_snn.bounds.prefix_correlation import prefix_correlation_bound
from tempocert_snn.verification.rational import rational_exhaustive


def pilot_splits():
    """15 mirrored order pairs, grouped before an independently fixed split.

    Each input line has exactly one event. At epsilon=1 the minimum gap of
    three leaves opposite-label threat sets disjoint. Only 30 synthetic inputs.
    """
    pairs=[(a,b) for a,b in itertools.combinations(range(8),2) if b-a>=3]
    order=np.random.default_rng(20261015).permutation(len(pairs)).tolist()
    groups=[]
    for i in order:
        a,b=pairs[i]
        groups.append([(EventStream.from_pairs(8,2,[(0,a),(1,b)]),0),
                       (EventStream.from_pairs(8,2,[(1,a),(0,b)]),1)])
    return dict(train=sum(groups[:9],[]),validation=sum(groups[9:12],[]),
                test=sum(groups[12:],[]))


def affine_objective(model,streams,labels,*,epsilon,weight,slope_cap=None):
    if not np.isfinite(weight) or not 0<=weight<=1:raise ValueError('weight')
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    y=_labels(model,labels,len(streams))
    clean=F.cross_entropy(batch_logits(model,streams,surrogate=True),y)
    if weight:
        values=[]
        for stream,label in zip(streams,labels,strict=True):
            r=torch_capacity_affine_margin(model,stream,epsilon,label,slope_cap=slope_cap)
            if r['status']!='complete' or r['is_certificate']:raise RuntimeError('optimization bound unavailable or mislabelled')
            values.append(F.softplus(-r['training_margin']))
        proxy=torch.stack(values).mean()
    else:proxy=clean.new_zeros(())
    loss=(1-weight)*clean+weight*proxy
    if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite objective')
    return loss,dict(loss=float(loss.detach()),clean_loss=float(clean.detach()),
                     affine_proxy_loss=float(proxy.detach()),weight=weight)


def affine_epoch(model,rows,optimizer,*,generator,epsilon,weight,batch_size=6,slope_cap=None):
    if not rows or type(batch_size) is not int or batch_size<1:raise ValueError('batch')
    order=torch.randperm(len(rows),generator=generator).tolist()
    sums=dict(loss=0.,clean_loss=0.,affine_proxy_loss=0.,weight=0.,gradient_norm=0.)
    steps=0
    for start in range(0,len(order),batch_size):
        batch=[rows[i] for i in order[start:start+batch_size]]
        optimizer.zero_grad(set_to_none=True)
        loss,stats=affine_objective(model,[s for s,y in batch],[y for s,y in batch],epsilon=epsilon,weight=weight,slope_cap=slope_cap)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        stats['gradient_norm']=float(norm.detach());steps+=1
        optimizer.step()
        if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):raise FloatingPointError('nonfinite parameter')
        for key in sums:sums[key]+=stats[key]*len(batch)
    return {**{k:v/len(rows) for k,v in sums.items()},'optimizer_steps':steps}


@torch.no_grad()
def activity_report(model,rows):
    r=representation_report(model,rows)
    counts=np.asarray(r['spike_counts'],dtype=float)
    r.update(mean_firing_rate=float(counts.mean()/rows[0][0].horizon),
             mean_feature_variance=float(counts.var(axis=0).mean()),
             predicted_class_counts=[r['predictions'].count(c) for c in range(model.n_classes)],
             class_counts=[r['labels'].count(c) for c in range(model.n_classes)])
    r['collapse_flags']=dict(constant_features=r['mean_feature_variance']<=1e-12,
        all_cross_class_pairs_collide=r['cross_class_collision_rate']==1.,
        one_predicted_class=sum(v>0 for v in r['predicted_class_counts'])==1)
    return r


@torch.no_grad()
def verified_evaluation(model,rows,epsilon=1,*,limit=10000,prefix_work=20000):
    """Evaluate all labelled samples; rational audit must be exhaustive.

    Rates never condition on clean-correct subsets. The stronger 2B bound is
    reported separately from the training relaxation and audited individually.
    """
    if not rows:raise ValueError('empty evaluation')
    snapshot=numpy_snapshot(model);records=[]
    for index,(stream,label) in enumerate(rows):
        _labels(model,[label],1)
        a=capacity_affine_bound(snapshot,stream,epsilon,label)
        p=prefix_correlation_bound(snapshot,stream,epsilon,label,
            independent_work=prefix_work,pair_work=prefix_work,max_candidates=6)
        exact=rational_exhaustive(snapshot,stream,epsilon,label,limit=limit)
        if not exact['exhaustive']:raise RuntimeError('rational audit truncated; evaluation inconclusive')
        if a['lower_margin'] is None or p['lower_margin'] is None:raise RuntimeError('verifier unavailable')
        for name,b in [('affine',a),('prefix',p)]:
            if Fraction(b['lower_margin'])>exact['minimum_margin']:raise AssertionError(f'{name} exceeds rational minimum')
            if b['certified'] and exact['minimum_margin']<=0:raise AssertionError(f'{name} false certificate')
        pred=snapshot.simulate(stream.to_dense()).predicted_class
        records.append(dict(index=index,label=label,prediction=pred,clean_correct=pred==label,
            affine_margin=a['lower_margin'],affine_certified=a['certified'],prefix_margin=p['lower_margin'],
            prefix_certified=p['certified'],combined_certified=a['certified'] or p['certified'],
            exact_margin_fraction=str(exact['minimum_margin']),exact_robust=exact['minimum_margin']>0,
            schedules=exact['schedules'],prefix_incomplete_groups=p['incomplete_group_calls']))
    n=len(records)
    return dict(n=n,epsilon=epsilon,clean_accuracy=sum(r['clean_correct'] for r in records)/n,
        affine_certified_accuracy=sum(r['affine_certified'] for r in records)/n,
        prefix_certified_accuracy=sum(r['prefix_certified'] for r in records)/n,
        combined_certified_accuracy=sum(r['combined_certified'] for r in records)/n,
        exact_robust_accuracy=sum(r['exact_robust'] for r in records)/n,
        audit_complete=True,audit_schedules=sum(r['schedules'] for r in records),
        enclosure_violations=0,false_positive_certificates=0,rows=records)
