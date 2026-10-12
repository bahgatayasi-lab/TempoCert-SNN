"""Fresh random hidden training and fixed broader rate-matched motifs."""
import numpy as np
import torch
from tempocert_snn.events import EventStream
from tempocert_snn.training.capacity_pilot import pilot_splits, affine_epoch, activity_report
from tempocert_snn.training.diagnostics import build_model
from tempocert_snn.training.mixed_readout import mixed_profiles

FRESH_SEEDS = [59, 71, 89, 103, 127]


def motif_rows(horizon, offsets, pattern, starts):
    if (type(horizon) is not int or horizon < 1 or not offsets or
        len(offsets) != len(pattern) or len(offsets) % 2 or
        any(type(t) is not int or t < 0 for t in offsets) or
        offsets[0] != 0 or any(b-a < 3 for a,b in zip(offsets, offsets[1:])) or
        any(type(p) is not int or p not in (0,1) for p in pattern) or
        pattern[0] != 0 or sum(pattern) != len(pattern)//2 or not starts or
        len(set(starts)) != len(starts) or
        any(type(a) is not int or a < 0 or a+offsets[-1] >= horizon for a in starts)):
        raise ValueError('balanced, separated binary motif and valid placements required')
    return [(EventStream.from_pairs(horizon,2,
            [(y ^ p, a+t) for p,t in zip(pattern,offsets)]),y)
            for a in starts for y in (0,1)]


def fresh_profiles():
    profiles=mixed_profiles()
    new={
        'new_irregular_gap_h20':motif_rows(20,[0,3,7,11],[0,1,0,1],[3,4]),
        'new_blocked_lines_h18':motif_rows(18,[0,3,6,9],[0,0,1,1],[4,5]),
        'new_six_events_h23':motif_rows(23,[0,3,6,9,12,15],[0,1,0,1,0,1],[3,4])}
    for p in profiles.values():p['challenges'].update(new)
    return profiles


def train_fresh_source(seed, *, warmup_epochs=160, continuation_epochs=40, record=None):
    """Same clean source recipe as earlier phases, initialized from scratch.

    Training uses inherited single-event rows only. Fixed final weights are
    returned even when the clean learning gate fails; never retry or select.
    """
    if (type(seed) is not int or seed < 0 or
        any(type(x) is not int or x < 1 for x in [warmup_epochs,continuation_epochs])):
        raise ValueError('nonnegative seed and positive epoch budgets required')
    model=build_model('candidate',seed)
    splits=pilot_splits()
    initial={k:activity_report(model,splits[k]) for k in ['train','validation']}
    history=[]
    for stage,epochs,lr,shuffle in [('warmup',warmup_epochs,.005,seed+1),
                                   ('clean_continuation',continuation_epochs,.001,seed+100)]:
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        gen=torch.Generator().manual_seed(shuffle)
        for epoch in range(1,epochs+1):
            stats=affine_epoch(model,splits['train'],opt,generator=gen,epsilon=0,weight=0.)
            if epoch==1 or epoch%20==0 or epoch==epochs:
                r=dict(stage=stage,epoch=epoch,**stats,
                    train=activity_report(model,splits['train']),
                    validation=activity_report(model,splits['validation']))
                history.append(r)
                if record is not None:record(model,opt,gen,r)
    final={k:activity_report(model,splits[k]) for k in ['train','validation']}
    return model,dict(seed=seed,initial=initial,final=final,history=history,
        clean_learning_gate=all(r['accuracy']==1. for r in final.values()),
        source_policy='fixed epochs from fresh random initialization; no retries, selection or exclusions')
