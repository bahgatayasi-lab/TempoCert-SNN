"""تجربة فصل مساهمة طبقة الإخراج والحدود الفيزيائية؛ ليست مقيّم شهادات عدديًا موثوقًا."""
import torch

def alignment_bounds(model,stream,epsilon,target):
    # نحتفظ بكل وجهة مسموحة لكل حدث، ونحذف الإحداثيات غير المسموحة فقط.
    if type(epsilon) is not int or epsilon<0:raise ValueError('epsilon')
    ref=model.readout_weight;E=len(stream.events);D=min(2*epsilon+1,stream.horizon)
    slots=torch.full((E,D),-1,dtype=torch.long,device=ref.device)
    for i,event in enumerate(stream.events):
        dest=list(range(max(0,event.time-epsilon),min(stream.horizon-1,event.time+epsilon)+1));slots[i,:len(dest)]=torch.tensor(dest,device=ref.device)
    mask=slots>=0
    def zero(n):return ref.new_zeros((n,E,D)),ref.new_zeros(n)
    def support(f,upper=False):
        costs=f[0].masked_fill(~mask[None],float('-inf') if upper else float('inf'))
        return f[1]+(torch.amax(costs,dim=-1) if upper else torch.amin(costs,dim=-1)).sum(-1)
    def linear(W,b,L,U):
        pos=torch.clamp(W,min=0);neg=torch.clamp(W,max=0)
        return ((torch.einsum('oi,ied->oed',pos,L[0])+torch.einsum('oi,ied->oed',neg,U[0]),pos@L[1]+neg@U[1]+b),(torch.einsum('oi,ied->oed',pos,U[0])+torch.einsum('oi,ied->oed',neg,L[0]),pos@U[1]+neg@L[1]+b))
    physical_low=ref.new_zeros(model.layers[-1].out_features);physical_high=physical_low.clone();negative_spike_lowers=0;above_one_spike_uppers=0
    prev=[(zero(l.out_features),zero(l.out_features)) for l in model.layers];spikes=[(zero(l.out_features),zero(l.out_features)) for l in model.layers];counts=[zero(model.layers[-1].out_features),zero(model.layers[-1].out_features)]
    for t in range(stream.horizon):
        x=ref.new_zeros((stream.n_lines,E,D))
        for i,e in enumerate(stream.events):x[e.line,i]=(slots[i]==t).to(ref.dtype)
        L=(x,ref.new_zeros(stream.n_lines));U=L
        for j,l in enumerate(model.layers):
            dl,du=linear(l.weight,l.bias,L,U);pl,pu=prev[j];sl,su=spikes[j]
            ml=tuple(l.beta*a+b-l.theta*c for a,b,c in zip(pl,dl,su));mu=tuple(l.beta*a+b-l.theta*c for a,b,c in zip(pu,du,sl));low=support(ml);high=support(mu,True);off=high<l.theta;on=low>=l.theta;unstable=~(off|on)
            alpha=1/torch.clamp(high-low,min=torch.finfo(ref.dtype).eps)
            L=(torch.where(unstable[:,None,None],alpha[:,None,None]*ml[0],torch.zeros_like(ml[0])),torch.where(on,torch.ones_like(low),torch.where(unstable,alpha*(ml[1]-l.theta),torch.zeros_like(low))))
            U=(torch.where(unstable[:,None,None],alpha[:,None,None]*mu[0],torch.zeros_like(mu[0])),torch.where(off,torch.zeros_like(high),torch.where(unstable,1+alpha*(mu[1]-l.theta),torch.ones_like(high))))
            prev[j]=(ml,mu);spikes[j]=(L,U)
        # نضيف حدود 0 و1 إلى المجاميع العددية فقط؛ لا نغير ديناميكيات التقريب الموروثة.
        spike_low=support(L);spike_high=support(U,True)
        negative_spike_lowers+=int((spike_low.detach() < -1e-10).sum())
        above_one_spike_uppers+=int((spike_high.detach() > 1+1e-10).sum())
        physical_low=physical_low+torch.clamp(spike_low,min=0)
        physical_high=physical_high+torch.clamp(spike_high,max=1)
        counts=[tuple(a+b for a,b in zip(counts[0],L)),tuple(a+b for a,b in zip(counts[1],U))]
    # نفس طريقة نشر طبقة الإخراج وفروق الفئات في التطبيق الأصلي.
    lo,hi=linear(model.readout_weight,model.readout_bias,*counts)
    values=[]
    for other in range(model.n_classes):
        if other!=target:values.append(support(((lo[0][target]-hi[0][other])[None],(lo[1][target]-hi[1][other])[None]))[0])
    original=torch.stack(values).amin()
    count_low=support(counts[0]);count_high=support(counts[1],True)
    # كل حد عددي صحيح للعدد يمكن تقاطعه مع الحدود الفيزيائية ومجموع حدود النبضات.
    clipped_low=torch.maximum(count_low,physical_low)
    clipped_high=torch.minimum(count_high,physical_high)
    if bool((clipped_low.detach()>clipped_high.detach()+1e-8).any()):raise ArithmeticError('empty count interval')
    folded=[];boxes=[]
    for other in range(model.n_classes):
        if other==target:continue
        difference=(model.readout_weight[target]-model.readout_weight[other])[None]
        bias=(model.readout_bias[target]-model.readout_bias[other])[None]
        lower,_=linear(difference,bias,*counts)
        folded.append(support(lower)[0])
        boxes.append(bias[0]+(difference[0].clamp(min=0)*clipped_low+difference[0].clamp(max=0)*clipped_high).sum())
    folded=torch.stack(folded);boxes=torch.stack(boxes)
    return {'original':original,'folded':folded.amin(),'physical_box':boxes.amin(),
            'aligned':torch.maximum(folded,boxes).amin(),
            'count_low':count_low,'count_high':count_high,'physical_low':clipped_low,'physical_high':clipped_high,
            'negative_spike_lowers':negative_spike_lowers,'above_one_spike_uppers':above_one_spike_uppers,
            'negative_count_lowers':int((count_low.detach() < -1e-10).sum()),
            'above_horizon_count_uppers':int((count_high.detach() > stream.horizon+1e-10).sum())}
