"""Numerical trace extrema on legal schedules and fractional stress samples."""
import numpy as np
import torch
from tempocert_snn.bounds.torch_et_ibp import torch_event_transport_ibp
from tempocert_snn.bounds.transport import build_transport_outer_relaxation
from tempocert_snn.training.harness import numpy_snapshot
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule
from tempocert_snn.verification.exhaustive import class_margin


@torch.no_grad()
def trace_diagnosis(model,stream,epsilon,target_class,max_schedules=100000):
    ref=numpy_snapshot(model)
    traces=[ref.simulate(apply_schedule(stream,q,epsilon),trace=True)
            for q in enumerate_legal_schedules(stream,epsilon,max_schedules=max_schedules)]
    b=torch_event_transport_ibp(model,stream,epsilon,target_class=target_class)
    layers=[]
    for i in range(len(model.layers)):
        u=np.stack([t.membranes[i] for t in traces]);sp=np.stack([t.spikes[i] for t in traces])
        blo=b.membrane_lower[i].cpu().numpy();bhi=b.membrane_upper[i].cpu().numpy()
        # Floating-point numerical audit; no outward rounding claim.
        if np.any(blo>u.min(0)+1e-9) or np.any(bhi<u.max(0)-1e-9):
            raise AssertionError('membrane enclosure failure')
        layers.append(dict(layer=i,exact_membrane_min=u.min(0).tolist(),exact_membrane_max=u.max(0).tolist(),
            bound_membrane_min=blo.tolist(),bound_membrane_max=bhi.tolist(),
            exact_spike_min=sp.min(0).tolist(),exact_spike_max=sp.max(0).tolist(),
            sum_of_pointwise_spike_min=sp.min(0).sum(0).tolist(),
            min_of_total_spike_count=sp.sum(1).min(0).tolist(),
            sum_of_pointwise_spike_max=sp.max(0).sum(0).tolist(),
            max_of_total_spike_count=sp.sum(1).max(0).tolist()))
    return dict(schedules=len(traces),layers=layers,
        bound_count_lower=b.spike_count_lower.cpu().tolist(),bound_count_upper=b.spike_count_upper.cpu().tolist())


def fractional_probe(model,stream,epsilon,target_class,*,samples=128,seed=17):
    """Search only: NOT a legal attack or a robustness certificate.

    Includes uniform per-event assignment, then fixed-seed Dirichlet samples.
    A nonpositive margin is evidence that this continuous outer domain admits
    a failure. Absence of one proves nothing. Source event mass stays one.
    """
    if samples<1:raise ValueError('positive sample count required')
    domain=build_transport_outer_relaxation(stream,epsilon)
    rng=np.random.default_rng(seed);ref=numpy_snapshot(model)
    best=None
    for k in range(samples):
        p=np.zeros_like(domain.candidate_mask,dtype=float)
        for i,row in enumerate(domain.candidate_mask):
            n=int(row.sum());p[i,row]=np.ones(n)/n if k==0 else rng.dirichlet(np.ones(n))
        x=np.zeros((stream.horizon,stream.n_lines))
        for i,e in enumerate(stream.events):x[:,e.line]+=p[i]
        logits=ref.simulate(x).logits; margin=class_margin(logits,target_class)
        if best is None or margin<best['margin']:
            best=dict(margin=margin,assignment=p.tolist(),dense=x.tolist(),logits=logits.tolist(),sample_index=k,
                      has_fractional_assignment=bool(np.any((p>0)&(p<1))))
    return dict(samples=samples,seed=seed,best=best,
                found_nonpositive_fractional_margin=best['margin']<=0 and best['has_fractional_assignment'])
