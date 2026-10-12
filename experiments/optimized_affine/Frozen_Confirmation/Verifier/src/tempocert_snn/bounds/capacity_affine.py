"""Outward-rounded counterpart of the capacity-aware affine training margin."""
from dataclasses import dataclass
import math
import numpy as np
from tempocert_snn.bounds.polynomial_transport import down,up,ordered_support
from tempocert_snn.models.lif import SoftResetLIFClassifier


@dataclass
class SlotForm:
    coefficients: np.ndarray
    bias: np.ndarray


def _support(form,stream,epsilon,maximum=False):
    value=form.bias.copy();rounder=up if maximum else down
    line_times=[[] for _ in range(stream.n_lines)]
    for e in stream.events:line_times[e.line].append(e.time)
    for line,times in enumerate(line_times):
        if not times:continue
        cost=form.coefficients[:,line,:]
        lo,hi=ordered_support(times,stream.horizon,epsilon,cost,cost)
        value=rounder(value+(hi if maximum else lo))
    return value


def _linear(W,b,lower,upper):
    n=W.shape[0];L,T=lower.coefficients.shape[1:]
    lc=np.zeros((n,L,T));uc=lc.copy();lb=b.copy();ub=b.copy()
    for i in range(W.shape[1]):
        w=W[:,i];positive=w>=0
        a=np.where(positive[:,None,None],lower.coefficients[i],upper.coefficients[i])
        z=np.where(positive[:,None,None],upper.coefficients[i],lower.coefficients[i])
        lc=down(lc+down(w[:,None,None]*a));uc=up(uc+up(w[:,None,None]*z))
        lb=down(lb+down(w*np.where(positive,lower.bias[i],upper.bias[i])))
        ub=up(ub+up(w*np.where(positive,upper.bias[i],lower.bias[i])))
    return SlotForm(lc,lb),SlotForm(uc,ub)


def _combine(terms,upper=False):
    rounder=up if upper else down
    coeff=np.zeros_like(terms[0][1].coefficients);bias=np.zeros_like(terms[0][1].bias)
    for v,f in terms:
        coeff=rounder(coeff+rounder(v*f.coefficients));bias=rounder(bias+rounder(v*f.bias))
    return SlotForm(coeff,bias)


def capacity_affine_bound(model,stream,epsilon,target_class=None,*,slope_floor=1e-6,
                          guard=1e-9,max_work_estimate=20000000,max_form_cells=5000000,slope_cap=None,diagnostics=False):
    if not isinstance(model,SoftResetLIFClassifier) or stream.n_lines!=model.input_features:raise ValueError('model/input dimensions')
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    if any(not math.isfinite(v) or v<=0 for v in (slope_floor,guard)):raise ValueError('positive finite floors/guard required')
    if any(type(v) is not int or v<1 for v in (max_work_estimate,max_form_cells)):raise ValueError('resource limits')
    H=sum(l.out_features for l in model.layers);T=stream.horizon;L=stream.n_lines;E=len(stream.events)
    estimate=4*E*(H+model.n_classes)*T*T
    cells=(L+H+model.n_classes)*L*T
    if estimate>max_work_estimate or cells>max_form_cells:return dict(status='resource_limit',lower_margin=None,certified=False,work_estimate=estimate,form_cells=cells)
    if target_class is None:target_class=model.simulate(stream.to_dense()).predicted_class
    if type(target_class) is not int or not 0<=target_class<model.n_classes:raise ValueError('target')
    if slope_cap is not None and (not math.isfinite(slope_cap) or slope_cap<=0):raise ValueError('positive finite slope cap required')
    zero=lambda n:SlotForm(np.zeros((n,L,T)),np.zeros(n))
    prevu=[(zero(l.out_features),zero(l.out_features)) for l in model.layers]
    prevs=[(zero(l.out_features),zero(l.out_features)) for l in model.layers]
    counts=(zero(model.layers[-1].out_features),zero(model.layers[-1].out_features))
    unstable_count=0;growth=[]
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            for t in range(T):
                coeff=np.zeros((L,L,T));coeff[np.arange(L),np.arange(L),t]=1.
                inputform=SlotForm(coeff,np.zeros(L));current=(inputform,inputform)
                for index,layer in enumerate(model.layers):
                    drive=_linear(layer.weight,layer.bias,*current)
                    ul=_combine([(layer.beta,prevu[index][0]),(1.,drive[0]),(-layer.theta,prevs[index][1])])
                    uu=_combine([(layer.beta,prevu[index][1]),(1.,drive[1]),(-layer.theta,prevs[index][0])],True)
                    l=_support(ul,stream,epsilon);u=_support(uu,stream,epsilon,True)
                    if not np.isfinite(l).all() or not np.isfinite(u).all():raise FloatingPointError('nonfinite support')
                    off=u<layer.theta;on=l>=layer.theta;unstable=~(off|on);unstable_count+=int(unstable.sum())
                    aL=np.zeros_like(l);aU=np.zeros_like(u)
                    # Rounded DOWN slopes satisfy the required upper limit.
                    for j in np.flatnonzero(unstable):
                        if u[j]>layer.theta:
                            denom=max(slope_floor,float(up(u[j]-layer.theta)))
                            aL[j]=max(0.,float(down(1./denom)))
                        denom=max(slope_floor,float(up(layer.theta-l[j])))
                        aU[j]=max(0.,float(down(1./denom)))
                    if slope_cap is not None:
                        # Treat the stored cap as an exact binary64 constant;
                        # min with an already downward-safe slope is still safe.
                        aL=np.minimum(aL,slope_cap);aU=np.minimum(aU,slope_cap)
                    slc=np.where(unstable[:,None,None],down(aL[:,None,None]*ul.coefficients),0.)
                    suc=np.where(unstable[:,None,None],up(aU[:,None,None]*uu.coefficients),0.)
                    lower_offset=down(-up(aL*layer.theta))
                    upper_offset=up(1.-down(aU*layer.theta))
                    slb=np.where(on,1.,np.where(unstable,down(down(aL*ul.bias)+lower_offset),0.))
                    sub=np.where(off,0.,np.where(unstable,up(up(aU*uu.bias)+upper_offset),1.))
                    sl=SlotForm(slc,slb);su=SlotForm(suc,sub)
                    if diagnostics:
                        def maxabs(*values):return max(float(np.max(np.abs(v))) for v in values)
                        growth.append(dict(time=t,layer=index,lower_slope_max=float(np.max(aL)),
                            upper_slope_max=float(np.max(aU)),unstable_thresholds=int(unstable.sum()),
                            membrane_coefficient_max=maxabs(ul.coefficients,uu.coefficients),
                            membrane_bias_max=maxabs(ul.bias,uu.bias),
                            membrane_support_width_max=float(np.max(up(u-l))),
                            spike_coefficient_max=maxabs(sl.coefficients,su.coefficients),
                            spike_bias_max=maxabs(sl.bias,su.bias)))
                    prevu[index]=(ul,uu);prevs[index]=(sl,su);current=(sl,su)
                counts=(_combine([(1.,counts[0]),(1.,current[0])]),_combine([(1.,counts[1]),(1.,current[1])],True))
            margins=[]
            for c in range(model.n_classes):
                if c==target_class:continue
                # True spike counts are nonnegative, so a downward-rounded
                # readout difference is a valid smaller coefficient.
                d=down(model.readout_weight[target_class]-model.readout_weight[c])
                bias=np.array([down(model.readout_bias[target_class]-model.readout_bias[c])])
                marginform=_linear(d.reshape(1,-1),bias,*counts)[0]
                margins.append(float(_support(marginform,stream,epsilon)[0]))
            margin=min(margins)
            if not math.isfinite(margin):raise FloatingPointError('nonfinite margin')
    except FloatingPointError as e:
        return dict(status='numerical_failure',reason=str(e),lower_margin=None,certified=False)
    return dict(status='complete',lower_margin=margin,certified=margin>guard,pairwise_lower_margins=margins,
                target_class=target_class,unstable_thresholds=unstable_count,work_estimate=estimate,
                arithmetic='outward-rounded exact-real binary64 parameter semantics',slope_cap=slope_cap,
                **({'growth_trace':growth} if diagnostics else {}))
