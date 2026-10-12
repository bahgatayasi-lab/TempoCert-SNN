"""تمثيل مضغوط لنفس التقريب الخطي السابق؛ الحساب هنا للتدريب وليس لإعلان الشهادات."""
import torch

def compact_margin(model,stream,epsilon,target):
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
        counts=[tuple(a+b for a,b in zip(counts[0],L)),tuple(a+b for a,b in zip(counts[1],U))]
    # نفس طريقة نشر طبقة الإخراج وفروق الفئات في التطبيق الأصلي.
    lo,hi=linear(model.readout_weight,model.readout_bias,*counts)
    values=[]
    for other in range(model.n_classes):
        if other!=target:values.append(support(((lo[0][target]-hi[0][other])[None],(lo[1][target]-hi[1][other])[None]))[0])
    return torch.stack(values).amin()
