"""Exact combinatorial projection for heuristic gradient-based attacks."""
import random
import numpy as np
import torch
from tempocert_snn.threat.retiming import RetimingSchedule,apply_schedule,is_legal_schedule
from tempocert_snn.threat.constructive_retiming import ConstructiveRetimer
from train_phase6b import dense_forward

def project(stream,cost,epsilon):
    """Maximize a floating linear score over legal capacity-one rasters."""
    shifts=[0]*len(stream.events)
    for line in range(stream.n_lines):
        events=[(i,e.time) for i,e in enumerate(stream.events) if e.line==line]
        prev={};parents=[]
        for rank,(i,t) in enumerate(events):
            curr={};parent={}
            for d in range(max(0,t-epsilon),min(stream.horizon-1,t+epsilon)+1):
                if rank==0:curr[d]=float(cost[d,line]);parent[d]=None
                else:
                    possible=[q for q in prev if q<d]
                    if possible:
                        q=max(possible,key=lambda q:prev[q]);curr[d]=prev[q]+float(cost[d,line]);parent[d]=q
            prev=curr;parents.append(parent)
        if not events:continue
        end=max(prev,key=lambda q:prev[q])
        for rank in range(len(events)-1,-1,-1):
            i,t=events[rank];shifts[i]=end-t;end=parents[rank][end]
    q=RetimingSchedule(tuple(shifts));assert is_legal_schedule(stream,q,epsilon);return q


def training_candidates(model,streams,labels,epsilon,seed,steps=1,restarts=2):
    """Identity + one gradient projection from each of two starts; detach attacks."""
    if restarts!=2:raise ValueError('This protocol uses two starts.')
    device=model.readout_weight.device;dtype=model.readout_weight.dtype
    y=torch.as_tensor(labels,dtype=torch.long,device=device)
    nominal=np.stack([s.to_dense() for s in streams]);best=torch.as_tensor(nominal,dtype=dtype,device=device)
    with torch.no_grad():best_loss=torch.nn.functional.cross_entropy(dense_forward(model,best)[0],y,reduction='none')
    schedules=[RetimingSchedule((0,)*len(s.events)) for s in streams]
    best_schedules=schedules.copy();pool=[]
    for restart in range(2):
        qs=schedules if restart==0 else [ConstructiveRetimer(s,epsilon).schedule(random.Random(seed+i)) for i,s in enumerate(streams)]
        for step in range(steps+1):
            arrays=np.stack([apply_schedule(s,q,epsilon) for s,q in zip(streams,qs)])
            x=torch.as_tensor(arrays,dtype=dtype,device=device).detach().requires_grad_(step<steps)
            logits,_=dense_forward(model,x,surrogate=step<steps)
            losses=torch.nn.functional.cross_entropy(logits,y,reduction='none')
            with torch.no_grad():
                mask=losses>best_loss;best=torch.where(mask[:,None,None],x.detach(),best);best_loss=torch.maximum(best_loss,losses.detach())
                for i,better in enumerate(mask.cpu().tolist()):
                    if better:best_schedules[i]=qs[i]
            if step<steps:
                grad=torch.autograd.grad(losses.sum(),x)[0].detach().cpu().numpy()
                if not np.isfinite(grad).all():raise FloatingPointError('Nonfinite attack gradient.')
                qs=[project(s,g,epsilon) for s,g in zip(streams,grad)]
    for s,q in zip(streams,best_schedules):assert is_legal_schedule(s,q,epsilon)
    return best.detach(),best_schedules
