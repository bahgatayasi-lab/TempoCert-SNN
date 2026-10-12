"""Oracle-only frozen-feature diagnosis. Never supplies training/certifier caches."""
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from tempocert_snn.bounds.cached_readout import hidden_fingerprint
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule,EnumerationLimitReached
from tempocert_snn.verification.rational import rational_simulate


def exact_feature_set(model,stream,epsilon,*,limit=10000):
    vectors={};n=0;nominal=None
    try:
        for schedule in enumerate_legal_schedules(stream,epsilon,max_schedules=limit):
            counts,_=rational_simulate(model,apply_schedule(stream,schedule,epsilon),0)
            vector=tuple(counts);vectors.setdefault(vector,tuple(schedule.shifts));n+=1
            if all(t==0 for t in schedule.shifts):nominal=vector
    except EnumerationLimitReached as e:
        raise RuntimeError('diagnostic enumeration truncated; no exact-set claim') from e
    if nominal is None:raise AssertionError('nominal schedule absent')
    return dict(hidden_sha256=hidden_fingerprint(model),horizon=stream.horizon,n_lines=stream.n_lines,
        epsilon=epsilon,events=[[e.line,e.time] for e in stream.events],schedules=n,
        nominal=list(nominal),vectors=[list(v) for v in sorted(vectors)],
        witness_shifts=[list(vectors[v]) for v in sorted(vectors)],exhaustive=True,
        scope='diagnostic oracle only; no training input or scalable certificate')


def readout_coefficients(model,label):
    if label not in (0,1):raise ValueError('binary label')
    d=[F(float(a))-F(float(b)) for a,b in zip(model.readout_weight[label],model.readout_weight[1-label])]
    b=F(float(model.readout_bias[label]))-F(float(model.readout_bias[1-label]))
    return d,b


def support(d,b,vectors):
    return min(b+sum((w*c for w,c in zip(d,v)),F(0)) for v in vectors)


def decompose_margin(model,features,cache,label,archived_lower):
    if hidden_fingerprint(model)!=features['hidden_sha256'] or cache.hidden_sha256!=features['hidden_sha256']:
        raise ValueError('stale diagnostic features or count cache')
    if (not features['exhaustive'] or features['epsilon']!=cache.epsilon or
        features['horizon']!=cache.horizon or features['n_lines']!=cache.n_lines or features['events']!=[list(e) for e in cache.events]):
        raise ValueError('diagnostic stream/threat mismatch')
    d,b=readout_coefficients(model,label);vectors=features['vectors']
    exact=support(d,b,vectors);projected=b;stored=b
    for group in cache.prefix_groups:
        coeff=[d[j] for j in group.neurons]
        projected+=support(coeff,F(0),[[v[j] for j in group.neurons] for v in vectors])
        stored+=support(coeff,F(0),group.vectors)
    archived=F(archived_lower)
    if not archived<=stored<=projected<=exact:raise AssertionError('support enclosure hierarchy violated')
    nominal=support(d,b,[features['nominal']])
    return dict(exact_margin=str(exact),exact_projected_margin=str(projected),stored_support_margin=str(stored),
        archived_lower_margin=str(archived),nominal_margin=str(nominal),
        cross_group_gap=str(exact-projected),within_group_gap=str(projected-stored),rounding_gap=str(stored-archived),
        exact_robust=exact>0,archived_certified=archived>F(1e-9),
        nominal_exact_prediction=label if nominal>0 else (1-label if nominal<0 else 0))


def collision_upper_bound(features,labels,*,nominal=False):
    if not features or len(features)!=len(labels) or any(y not in (0,1) for y in labels):raise ValueError('binary aligned rows')
    sets=[{tuple(f['nominal'])} if nominal else {tuple(v) for v in f['vectors']} for f in features]
    left=[i for i,y in enumerate(labels) if y==0];right=[i for i,y in enumerate(labels) if y==1]
    edges={i:[j for j in right if sets[i]&sets[j]] for i in left};matched={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in matched or augment(matched[j],seen):matched[j]=i;return True
        return False
    for i in left:augment(i,set())
    witnesses=[dict(row0=i,row1=j,vector=list(min(sets[i]&sets[j]))) for j,i in sorted(matched.items())]
    return dict(opposite_label_edges=sum(map(len,edges.values())),maximum_matching=len(matched),
        arbitrary_readout_accuracy_upper=(len(features)-len(matched))/len(features),matching_witnesses=witnesses,
        scope='exact combinatorial upper bound; no claim of achievable linear accuracy')


def separator_witness(features,labels,*,nominal=False):
    """Floating LP searches; only a Fraction-checked positive witness is proof.

    Fitted on all diagnostic rows: an oracle-assisted expressivity witness,
    NEVER a train/test result or a production readout-training method.
    """
    if not features or len(features)!=len(labels) or any(y not in (0,1) for y in labels):raise ValueError('binary aligned diagnostic rows')
    points=[];ys=[]
    for f,y in zip(features,labels):
        for v in ([f['nominal']] if nominal else f['vectors']):points.append(v);ys.append(1 if y==0 else -1)
    matrix=np.asarray(points,dtype=np.float64);sign=np.asarray(ys,dtype=np.float64)
    a=sign[:,None]*np.column_stack([matrix,np.ones(len(matrix))])
    result=linprog(np.zeros(a.shape[1]),A_ub=-a,b_ub=-np.ones(len(a)),bounds=[(None,None)]*a.shape[1],method='highs')
    if not result.success:return dict(status='no_verified_witness',solver_status=int(result.status),
        solver_message=result.message,proof_of_infeasibility=False)
    coeff=[F(float(v)) for v in result.x]
    margin=min(sign_i*(sum((w*c for w,c in zip(coeff[:-1],v)),F(0))+coeff[-1]) for v,sign_i in zip(points,ys))
    return dict(status='exact_verified_witness' if margin>0 else 'unverified_numerical_candidate',
        minimum_margin=str(margin),coefficient_fractions=[str(v) for v in coeff],proof_of_infeasibility=False,
        fitted_on_diagnostic_rows=True,scope='oracle-assisted expressivity control, not generalization or training')
