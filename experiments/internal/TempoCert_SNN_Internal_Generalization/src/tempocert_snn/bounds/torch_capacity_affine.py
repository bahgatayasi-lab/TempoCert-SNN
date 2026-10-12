"""Piecewise-differentiable affine margin over capacity-one event rasters.

Ordinary PyTorch arithmetic is for optimization; the separate NumPy evaluator
provides outward-rounded certificate values. No straight-through threshold
or detached-bound gradient is used in this relaxation.
"""
from dataclasses import dataclass
import math
import torch
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier


@dataclass
class SlotForm:
    coefficients: torch.Tensor # [feature, line, destination]
    bias: torch.Tensor


def minimize_slot_cost(coefficients,stream,epsilon):
    """Capacity-aware ordered matching; supports autograd through selected costs."""
    F,L,T=coefficients.shape
    if (L,T)!=(stream.n_lines,stream.horizon):raise ValueError('slot dimensions')
    value=coefficients.new_zeros(F)
    slot=torch.arange(T,device=coefficients.device)
    line_times=[[] for _ in range(L)]
    for e in stream.events:line_times[e.line].append(e.time)
    for line,times in enumerate(line_times):
        if not times:continue
        cost=coefficients[:,line,:];dp=torch.zeros_like(cost)
        for i,t in enumerate(sorted(times)):
            start=cost.new_zeros((F,1)) if i==0 else cost.new_full((F,1),float('inf'))
            prev=torch.cat((start,dp[:,:-1]),dim=1)
            allowed=(slot>=max(0,t-epsilon))&(slot<=min(T-1,t+epsilon))
            candidates=torch.where(allowed,prev+cost,cost.new_full(cost.shape,float('inf')))
            dp=torch.cummin(candidates,dim=1).values
        value=value+dp[:,-1]
    return value


def _support(form,stream,epsilon,maximum=False):
    if maximum:return form.bias-minimize_slot_cost(-form.coefficients,stream,epsilon)
    return form.bias+minimize_slot_cost(form.coefficients,stream,epsilon)


def _linear(W,b,lower,upper):
    pos=W.clamp_min(0);neg=W.clamp_max(0)
    return (SlotForm(torch.einsum('oi,ilt->olt',pos,lower.coefficients)+torch.einsum('oi,ilt->olt',neg,upper.coefficients),pos@lower.bias+neg@upper.bias+b),
            SlotForm(torch.einsum('oi,ilt->olt',pos,upper.coefficients)+torch.einsum('oi,ilt->olt',neg,lower.coefficients),pos@upper.bias+neg@lower.bias+b))


def _combine(terms):
    return SlotForm(sum(v*f.coefficients for v,f in terms),sum(v*f.bias for v,f in terms))


def torch_capacity_affine_margin(model,stream,epsilon,target_class=None,*,slope_floor=1e-6,max_work_estimate=20000000,max_form_cells=5000000,slope_cap=None,diagnostics=False):
    if not isinstance(model,TorchSoftResetLIFClassifier):raise ValueError('Torch LIF model required')
    if stream.n_lines!=model.input_features:raise ValueError('input dimensions')
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    if not math.isfinite(slope_floor) or slope_floor<=0:raise ValueError('slope floor')
    if any(type(v) is not int or v<1 for v in (max_work_estimate,max_form_cells)):raise ValueError('resource limits')
    if slope_cap is not None and (not math.isfinite(slope_cap) or slope_cap<=0):raise ValueError('positive finite slope cap required')
    ref=model.readout_weight
    if ref.dtype!=torch.float64:raise ValueError('Phase 2C validation requires float64')
    H=sum(l.out_features for l in model.layers);T=stream.horizon;L=stream.n_lines;E=len(stream.events)
    estimate=4*E*(H+model.n_classes)*T*T
    cells=(L+H+model.n_classes)*L*T
    if estimate>max_work_estimate or cells>max_form_cells:return dict(status='resource_limit',training_margin=None,is_certificate=False,work_estimate=estimate,form_cells=cells)
    if target_class is None:
        with torch.no_grad():target_class=model.simulate(torch.as_tensor(stream.to_dense(),dtype=ref.dtype,device=ref.device)).predicted_class
    if type(target_class) is not int or not 0<=target_class<model.n_classes:raise ValueError('target')
    zero=lambda n:SlotForm(ref.new_zeros((n,L,T)),ref.new_zeros(n))
    prevu=[(zero(l.out_features),zero(l.out_features)) for l in model.layers]
    prevs=[(zero(l.out_features),zero(l.out_features)) for l in model.layers]
    counts=(zero(model.layers[-1].out_features),zero(model.layers[-1].out_features))
    unstable_count=0;growth=[]
    for t in range(T):
        inputc=ref.new_zeros((L,L,T))
        inputc[torch.arange(L),torch.arange(L),t]=1.
        inputform=SlotForm(inputc,ref.new_zeros(L));current=(inputform,inputform)
        for index,layer in enumerate(model.layers):
            drive=_linear(layer.weight,layer.bias,*current)
            ul=_combine([(layer.beta,prevu[index][0]),(1.,drive[0]),(-layer.theta,prevs[index][1])])
            uu=_combine([(layer.beta,prevu[index][1]),(1.,drive[1]),(-layer.theta,prevs[index][0])])
            l=_support(ul,stream,epsilon);u=_support(uu,stream,epsilon,True)
            if not bool(torch.isfinite(l).all()) or not bool(torch.isfinite(u).all()):raise FloatingPointError('nonfinite membrane support')
            off=u<layer.theta;on=l>=layer.theta;unstable=~(off|on)
            unstable_count+=int(unstable.detach().sum())
            # Safe real-arithmetic envelopes: aL*(u-theta), 1+aU*(u-theta).
            denom_l=torch.where(unstable,(u-layer.theta).clamp_min(slope_floor),torch.ones_like(u))
            denom_u=torch.where(unstable,(layer.theta-l).clamp_min(slope_floor),torch.ones_like(l))
            aL=torch.where(unstable&(u>layer.theta),denom_l.reciprocal(),torch.zeros_like(u))
            aU=torch.where(unstable,denom_u.reciprocal(),torch.zeros_like(l))
            # Any smaller nonnegative slope retains the real-arithmetic envelope.
            if slope_cap is not None:
                aL=aL.clamp_max(slope_cap);aU=aU.clamp_max(slope_cap)
            sl=SlotForm(torch.where(unstable[:,None,None],aL[:,None,None]*ul.coefficients,torch.zeros_like(ul.coefficients)),
                        torch.where(on,torch.ones_like(l),torch.where(unstable,aL*(ul.bias-layer.theta),torch.zeros_like(l))))
            su=SlotForm(torch.where(unstable[:,None,None],aU[:,None,None]*uu.coefficients,torch.zeros_like(uu.coefficients)),
                        torch.where(off,torch.zeros_like(u),torch.where(unstable,1.+aU*(uu.bias-layer.theta),torch.ones_like(u))))
            if diagnostics:
                def maxabs(*values):return max(float(v.detach().abs().max()) for v in values)
                growth.append(dict(time=t,layer=index,lower_slope_max=float(aL.detach().max()),
                    upper_slope_max=float(aU.detach().max()),unstable_thresholds=int(unstable.detach().sum()),
                    membrane_coefficient_max=maxabs(ul.coefficients,uu.coefficients),
                    membrane_bias_max=maxabs(ul.bias,uu.bias),
                    membrane_support_width_max=float((u-l).detach().max()),
                    spike_coefficient_max=maxabs(sl.coefficients,su.coefficients),
                    spike_bias_max=maxabs(sl.bias,su.bias)))
            prevu[index]=(ul,uu);prevs[index]=(sl,su);current=(sl,su)
        counts=(_combine([(1.,counts[0]),(1.,current[0])]),_combine([(1.,counts[1]),(1.,current[1])]))
    competitors=[c for c in range(model.n_classes) if c!=target_class]
    margins=[]
    for c in competitors:
        d=model.readout_weight[target_class]-model.readout_weight[c]
        bias=(model.readout_bias[target_class]-model.readout_bias[c]).reshape(1)
        form=_linear(d.reshape(1,-1),bias,*counts)[0]
        margins.append(_support(form,stream,epsilon)[0])
    values=torch.stack(margins);margin=values.min()
    if not bool(torch.isfinite(margin)):raise FloatingPointError('nonfinite training margin')
    return dict(status='complete',training_margin=margin,pairwise_training_margins=values,target_class=target_class,
                is_certificate=False,unstable_thresholds=unstable_count,work_estimate=estimate,
                arithmetic='ordinary PyTorch float64; optimization value only',slope_cap=slope_cap,
                **({'growth_trace':growth} if diagnostics else {}))
