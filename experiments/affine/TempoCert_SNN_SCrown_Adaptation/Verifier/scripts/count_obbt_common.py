"""Frozen paired OBBT protocol and outward continuous RHS conversion."""
from fractions import Fraction as F
from itertools import product
from math import ceil, floor
import numpy as np
from block_a_common import setup as original_setup, box
from phase6b_common import ROOT, read, sha
from phase6a_methods import model_dict
from tempocert_snn.models.lif import LIFLayer, SoftResetLIFClassifier
from exact_prefix_cuts import add_cuts

ARMS = ['R0', 'R1', 'R2']

def suite(c):
    freeze=read(ROOT/'frozen_inputs/FREEZE_RECORD.json')
    for name in ['frozen_cases.json','frozen_configuration.json','frozen_controls.json']:
        assert sha(ROOT/'frozen_inputs'/name)==freeze['source_and_input_sha256'][name]
    assert c==read(ROOT/'frozen_inputs/frozen_configuration.json')
    cases=read(ROOT/'frozen_inputs/frozen_cases.json')
    assert len(cases)==32
    return cases

def setup(case,path,c):
    return original_setup(case,path,{**c,'epsilon':case['epsilon']})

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
    assert arm in ['R1','R2']
    if arm=='R1':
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
    g1=methods['R1']['mean_true_gap'];g2=methods['R2']['mean_true_gap']
    reduction=(g1-g2)/g1 if g1 is not None and g1>0 else None
    gain=methods['R2']['certificates']-methods['R1']['certificates']
    rate=sum(r['complete'] for r in records)/c['expected_cases']
    completed=len(exact)==c['expected_cases']
    invalid=sum(v['false_positives'] for v in methods.values())
    eligible=completed and invalid==0 and rate>=c['minimum_completion'] and reduction is not None and reduction>=c['minimum_gap_reduction'] and gain>=c['minimum_additional_certificates']
    decision='PROVISIONAL_UTILITY_SCREEN_PASS_PENDING_AUDIT' if eligible else ('STOP_INTEGER_ROUNDING_UTILITY_CLAIM' if completed else 'INCONCLUSIVE_INCOMPLETE')
    return dict(status='complete' if completed else 'incomplete',expected_cases=c['expected_cases'],recorded_cases=len(records),exact_completed=len(exact),exact_strictly_robust=sum(F(r['exact_global'])>0 for r in exact),all_requested_solves_successful=sum(r['complete'] for r in records),completion_rate=rate,methods=methods,R2_vs_R1_gap_reduction=reduction,R2_vs_R1_additional_certificates=gain,
                R2_improved_over_R1=sum(F(r['lower']['R2'])>F(r['lower']['R1']) for r in exact),
                R1_improved_over_R0=sum(F(r['lower']['R1'])>F(r['lower']['R0']) for r in exact),decision=decision,audit_required=True,training_performed=False,independent_replication=False,publication_ready=False,
                timing_note='R1/R2 standalone costs each include shared setup, R0 root lower-bound fallback work, and the same auxiliary stage. Actual run computes the shared stage once. Oracle and audit are separate; tiny-instance timings are hardware-sensitive.')
