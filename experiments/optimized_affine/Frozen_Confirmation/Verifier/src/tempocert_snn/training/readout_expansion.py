"""Fixed synthetic expansion; cached certificates and independent exact audits."""
from fractions import Fraction
import numpy as np
import torch
from tempocert_snn.events import EventStream
from tempocert_snn.training.capacity_pilot import pilot_splits
from tempocert_snn.training.readout_pilot import readout_challenge
from tempocert_snn.training.harness import numpy_snapshot
from tempocert_snn.bounds.cached_readout import cached_readout_bound
from tempocert_snn.verification.rational import rational_exhaustive


def order_rows(horizon, gap, *, repeats=1):
    """All translations and both labels; counts cannot identify the label."""
    if any(type(x) is not int or x < 1 for x in (horizon, gap, repeats)):
        raise ValueError('positive integer fixture dimensions required')
    span = (2 * repeats - 1) * gap
    if span >= horizon:
        raise ValueError('motif does not fit horizon')
    return [(EventStream.from_pairs(horizon, 2,
             [(y if j % 2 == 0 else 1-y, a+j*gap) for j in range(2*repeats)]), y)
            for a in range(horizon-span) for y in (0, 1)]


def expansion_profiles():
    old = pilot_splits()
    return {
        'radius1': dict(epsilon=1, train=old['train'], validation=old['validation'],
            challenges={'reference_h9': readout_challenge(),
                        'gap3_h12': order_rows(12, 3),
                        'gap5_h12': order_rows(12, 5),
                        'repeated_gap3_h12': order_rows(12, 3, repeats=2)}),
        'radius2': dict(epsilon=2, train=order_rows(12, 5),
            validation=order_rows(13, 5),
            challenges={'gap5_h15': order_rows(15, 5)})}


def serialize_rows(rows):
    return [dict(horizon=s.horizon, n_lines=s.n_lines,
                 events=[[e.line, e.time] for e in s.events], label=y) for s,y in rows]


def serialize_profiles(profiles):
    return {name: dict(epsilon=p['epsilon'], train=serialize_rows(p['train']),
            validation=serialize_rows(p['validation']),
            challenges={k:serialize_rows(v) for k,v in p['challenges'].items()})
            for name,p in profiles.items()}


@torch.no_grad()
def evaluate_expansion(model, rows, caches_by_budget, *, epsilon, limit=10000):
    """Audit every budget against one exact oracle call per model/sample.

    The oracle is never passed to training. No online verifier portfolio is
    mixed into these rates: the reported bound is the actual cached objective.
    """
    if not rows or not caches_by_budget or type(epsilon) is not int or epsilon < 0:
        raise ValueError('invalid evaluation inputs')
    if any(len(cs) != len(rows) for cs in caches_by_budget.values()):
        raise ValueError('cache alignment')
    reference = numpy_snapshot(model)
    records = []
    for index,(stream,y) in enumerate(rows):
        if type(y) is not int or y not in (0,1):
            raise ValueError('binary true label required')
        exact = rational_exhaustive(reference,stream,epsilon,y,limit=limit)
        if not exact['exhaustive']:
            raise RuntimeError('rational audit truncated')
        r = dict(index=index,label=y,
            prediction=reference.simulate(stream.to_dense()).predicted_class,
            exact_margin_fraction=str(exact['minimum_margin']),
            exact_robust=exact['minimum_margin'] > 0,schedules=exact['schedules'],budgets={})
        for budget,cs in caches_by_budget.items():
            c = cs[index]
            if (c.epsilon != epsilon or c.horizon != stream.horizon or
                c.n_lines != stream.n_lines or c.events != tuple((e.line,e.time) for e in stream.events)):
                raise ValueError('cache/stream/radius mismatch')
            b = {mode:cached_readout_bound(reference,c,y,mode=mode) for mode in ('interval','prefix')}
            for mode,v in b.items():
                if v['lower_margin'] is None:
                    raise RuntimeError('certificate unavailable')
                if Fraction(v['lower_margin']) > exact['minimum_margin']:
                    raise AssertionError(f'{budget}/{mode} enclosure violation')
                if v['certified'] and exact['minimum_margin'] <= 0:
                    raise AssertionError(f'{budget}/{mode} false certificate')
            r['budgets'][str(budget)] = dict(
                **{mode+'_margin':v['lower_margin'] for mode,v in b.items()},
                **{mode+'_certified':v['certified'] for mode,v in b.items()},
                fallback_groups=c.fallback_groups,work=c.work)
        records.append(r)
    n = len(records)
    return dict(n=n,epsilon=epsilon,
        clean_accuracy=sum(r['prediction']==r['label'] for r in records)/n,
        exact_robust_accuracy=sum(r['exact_robust'] for r in records)/n,
        budgets={str(b):dict(**{mode+'_certified_accuracy':
            sum(r['budgets'][str(b)][mode+'_certified'] for r in records)/n
            for mode in ('interval','prefix')},
            mean_fallback_groups=float(np.mean([r['budgets'][str(b)]['fallback_groups'] for r in records])))
            for b in caches_by_budget},
        audit_complete=True,audit_schedules=sum(r['schedules'] for r in records),
        enclosure_violations=0,false_positive_certificates=0,rows=records)


def summarize_expansion(results, head_seeds, budgets):
    """Equal-weight each backbone; head repeats are nested, not new backbones."""
    metrics = ['clean_accuracy','exact_robust_accuracy']
    table, aggregates, paired = [], {}, []
    for result in results:
        for profile,p in result['profiles'].items():
            for head_seed,h in p['head_runs'].items():
                for arm,a in h['arms'].items():
                    for condition,e in a['challenges'].items():
                        for budget in budgets:
                            table.append(dict(backbone_seed=result['backbone_seed'],head_seed=int(head_seed),
                                profile=profile,condition=condition,arm=arm,budget=budget,
                                **{k:e[k] for k in metrics},
                                **e['budgets'][str(budget)],hidden_unchanged=a['hidden_unchanged']))
    for profile,condition in sorted({(r['profile'],r['condition']) for r in table}):
        key=profile+'/'+condition;aggregates[key]={}
        for arm in ['frozen_initial','clean_head','interval_head','prefix_head']:
            aggregates[key][arm]={}
            for budget in budgets:
                selected=[r for r in table if (r['profile'],r['condition'],r['arm'],r['budget']) == (profile,condition,arm,budget)]
                entry=dict(completed_backbones=len({r['backbone_seed'] for r in selected}),
                           completed_head_runs=len(selected))
                for metric in metrics+['interval_certified_accuracy','prefix_certified_accuracy']:
                    means={str(s):float(np.mean([r[metric] for r in selected if r['backbone_seed']==s]))
                           for s in sorted({r['backbone_seed'] for r in selected})}
                    values=list(means.values())
                    entry[metric]=dict(mean=float(np.mean(values)) if values else None,
                        backbone_mean_std=float(np.std(values,ddof=1)) if len(values)>1 else None,
                        per_backbone_mean=means)
                aggregates[key][arm][str(budget)]=entry
        for result in results:
            hs=result['profiles'][profile]['head_runs']
            gains=[hs[str(s)]['arms']['prefix_head']['challenges'][condition]['budgets'][str(max(budgets))]['prefix_certified_accuracy']-
                   hs[str(s)]['arms']['clean_head']['challenges'][condition]['budgets'][str(max(budgets))]['prefix_certified_accuracy']
                   for s in head_seeds if str(s) in hs]
            paired.append(dict(profile=profile,condition=condition,backbone_seed=result['backbone_seed'],
                completed_head_runs=len(gains),mean_prefix_minus_clean=float(np.mean(gains)) if gains else None,
                per_head_seed={str(s):v for s,v in zip([s for s in head_seeds if str(s) in hs],gains)}))
    return aggregates,paired,table
