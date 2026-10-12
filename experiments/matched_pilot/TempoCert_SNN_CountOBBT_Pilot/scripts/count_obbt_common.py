"""Frozen paired OBBT protocol and outward continuous RHS conversion."""
from fractions import Fraction as F
from itertools import product
from math import ceil, floor
import numpy as np
from block_a_common import setup, box
from phase6a_methods import model_dict
from tempocert_snn.models.lif import LIFLayer, SoftResetLIFClassifier
from exact_prefix_cuts import add_cuts

ARMS = ['B0', 'B1', 'B2']

def suite(c):
    result = []
    for T,H,E,signed,seed in product([6,10],[3,5],[3,5],[False,True],c['seeds']):
        rng = np.random.default_rng(np.random.SeedSequence([seed,T,H,E,int(signed)]))
        cells = rng.choice(2*T,size=E,replace=False)
        events = sorted([[int(v%2),int(v//2)] for v in cells])
        w = rng.integers(-4 if signed else 0,17,size=(H,2))/16.
        b = rng.integers(-2,5,size=H)/16.
        rw = rng.integers(-8,9,size=(3,H))/8.
        rb = rng.integers(-4,5,size=3)/8.
        m = SoftResetLIFClassifier((LIFLayer(w,b,.875,1.),),rw,rb)
        result.append(dict(name=f'obbt_T{T}_H{H}_E{E}_S{int(signed)}_{seed}',horizon=T,lines=2,events=events,model=model_dict(m),factors=dict(T=T,H=H,events=E,signed=signed,seed=seed)))
    assert len(result)==32
    return result

def upper_float(x):
    """Smallest binary64 >= the exact RHS; fail closed on overflow."""
    x = F(x); v = float(x)
    if not np.isfinite(v): raise ArithmeticError('Nonfinite continuous RHS')
    if F(v)<x: v=float(np.nextafter(v,np.inf))
    assert np.isfinite(v) and F(v)>=x
    assert F(float(np.nextafter(v,-np.inf)))<x
    return v

def cut_record(prefix,neuron,low,high,l,u,lcert,ucert):
    lower=max(F(low),F(l)); upper=min(F(high),-F(u))
    assert F(low)<=lower<=upper<=F(high)
    irlower=max(low,ceil(lower)); irupper=min(high,floor(upper))
    assert irlower<=irupper
    return dict(prefix=prefix,neuron=neuron,base_lower=low,base_upper=high,
                continuous_lower=str(lower),continuous_upper=str(upper),
                upper_rhs=upper_float(upper),negative_lower_rhs=upper_float(-lower),
                integer_lower=irlower,integer_upper=irupper,
                min_certificate=lcert,negative_max_certificate=ucert)

def with_cuts(p,records,arm):
    assert arm in ['B1','B2']
    if arm=='B1':
        # add_cuts negates lower. Both RHS values are already rounded upwards.
        rows=[dict(prefix=r['prefix'],neuron=r['neuron'],lower=-r['negative_lower_rhs'],upper=r['upper_rhs']) for r in records]
    else:
        rows=[dict(prefix=r['prefix'],neuron=r['neuron'],lower=r['integer_lower'],upper=r['integer_upper']) for r in records]
    return add_cuts(p,rows)

def value(r):
    return F(r['exact_dual_lower'] if r['status']=='solved' else r['retained_lower'])

def summarize(records,c):
    exact=[r for r in records if r.get('exact_global') is not None]
    methods={}
    for a in ARMS:
        gaps=[float(F(r['exact_global'])-F(r['lower'][a])) for r in exact]
        methods[a]=dict(certificates=sum(F(r['lower'][a])>0 for r in exact),
                       mean_true_gap=float(np.mean(gaps)) if gaps else None,
                       false_positives=sum(F(r['lower'][a])>0 and F(r['exact_global'])<=0 for r in exact),
                       mean_standalone_seconds=float(np.mean([r['method_seconds'][a] for r in exact])) if exact else None)
    g1=methods['B1']['mean_true_gap'];g2=methods['B2']['mean_true_gap']
    reduction=(g1-g2)/g1 if g1 is not None and g1>0 else None
    gain=methods['B2']['certificates']-methods['B1']['certificates']
    rate=sum(r['complete'] for r in records)/c['expected_cases']
    completed=len(exact)==c['expected_cases']
    invalid=sum(v['false_positives'] for v in methods.values())
    eligible=completed and invalid==0 and rate>=c['minimum_completion'] and reduction is not None and reduction>=c['minimum_gap_reduction'] and gain>=c['minimum_additional_certificates']
    decision='PROVISIONAL_UTILITY_SCREEN_PASS_PENDING_AUDIT' if eligible else ('STOP_INTEGER_ROUNDING_UTILITY_CLAIM' if completed else 'INCONCLUSIVE_INCOMPLETE')
    return dict(status='complete' if completed else 'incomplete',expected_cases=c['expected_cases'],recorded_cases=len(records),exact_completed=len(exact),all_requested_solves_successful=sum(r['complete'] for r in records),completion_rate=rate,methods=methods,B2_vs_B1_gap_reduction=reduction,B2_vs_B1_additional_certificates=gain,
                B2_improved_over_B1=sum(F(r['lower']['B2'])>F(r['lower']['B1']) for r in exact),
                B1_improved_over_B0=sum(F(r['lower']['B1'])>F(r['lower']['B0']) for r in exact),decision=decision,audit_required=True,training_performed=False,independent_replication=False,publication_ready=False,
                timing_note='B1/B2 standalone costs each include shared setup, B0 root lower-bound fallback work, and the same auxiliary stage. Actual run computes the shared stage once. Oracle and audit are separate; tiny-instance timings are hardware-sensitive.')
