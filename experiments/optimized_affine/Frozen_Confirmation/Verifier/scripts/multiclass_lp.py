"""Multiclass local fixed-envelope LP surrogate. Solver outputs are never certificates."""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from tempocert_snn.bounds.polynomial_transport import transport_profiles,down,up,add,scale,sub
def numpy_snapshot(model):
    # Fixed-model verification uses the NumPy reference directly; Torch is optional.
    if hasattr(model, "layers"):
        return model
    from tempocert_snn.training.harness import numpy_snapshot as snapshot
    return snapshot(model)

@dataclass
class LPContext:
    stream:object
    radius:float
    weight_center:np.ndarray
    bias_center:np.ndarray
    weight_low:np.ndarray
    weight_high:np.ndarray
    bias_low:np.ndarray
    bias_high:np.ndarray
    beta:float
    theta:float
    lower:np.ndarray
    upper:np.ndarray
    slots:list
    capacities:list

def make_context(tm,stream,epsilon=1,radius=.01):
    # Zero radius is permitted for a fixed-model diagnostic; outward rounding remains.
    m=numpy_snapshot(tm);assert len(m.layers)==1 and m.n_classes>=2 and np.isfinite(radius) and radius>=0
    layer=m.layers[0];T=stream.horizon;H=layer.out_features;profile=transport_profiles(stream,epsilon,layer.beta)
    wl=down(layer.weight-radius);wu=up(layer.weight+radius);bl=down(layer.bias-radius);bu=up(layer.bias+radius)
    def linear_range(xlo,xhi,include_bias):
        lo=np.broadcast_to(bl if include_bias else np.zeros(H),(T,H)).copy();hi=np.broadcast_to(bu if include_bias else np.zeros(H),(T,H)).copy()
        for k in range(stream.n_lines):
            lo=down(lo+down(np.minimum(xlo[:,k,None]*wl[:,k],xhi[:,k,None]*wl[:,k])))
            hi=up(hi+up(np.maximum(xlo[:,k,None]*wu[:,k],xhi[:,k,None]*wu[:,k])))
        return lo,hi
    fl,fu=linear_range(profile['filtered_lower'],profile['filtered_upper'],False);dl,du=linear_range(profile['instantaneous_lower'],profile['instantaneous_upper'],True)
    bias=(np.zeros(H),np.zeros(H));previous=(np.zeros(H),np.zeros(H));spikes=(np.zeros(H),np.zeros(H));reset=(np.zeros(H),np.zeros(H));lower=[];upper=[]
    for t in range(T):
        bias=add(scale(bias,layer.beta),(bl,bu));reset=add(scale(reset,layer.beta),spikes)
        unrolled=sub(add((fl[t],fu[t]),bias),scale(reset,layer.theta));recurrent=sub(add(scale(previous,layer.beta),(dl[t],du[t])),scale(spikes,layer.theta))
        l=np.maximum(unrolled[0],recurrent[0]);u=np.minimum(unrolled[1],recurrent[1]);assert np.isfinite(l).all() and np.isfinite(u).all() and np.all(l<=u)
        lower.append(l);upper.append(u);previous=(l,u);spikes=((l>=layer.theta).astype(float),(u>=layer.theta).astype(float))
    slots=[];capacities={}
    for e,event in enumerate(stream.events):
        for t in range(max(0,event.time-epsilon),min(T,event.time+epsilon+1)):
            q=len(slots);slots.append((e,event.line,t));capacities.setdefault((event.line,t),[]).append(q)
    return LPContext(stream,radius,layer.weight.copy(),layer.bias.copy(),wl,wu,bl,bu,layer.beta,layer.theta,np.asarray(lower),np.asarray(upper),slots,list(capacities.values()))

def assemble(tm,ctx,target,competitor):
    m=numpy_snapshot(tm);layer=m.layers[0];assert 0<=target<m.n_classes and 0<=competitor<m.n_classes and target!=competitor and len(m.layers)==1
    assert float(layer.beta)==ctx.beta and float(layer.theta)==ctx.theta
    assert np.all(layer.weight>=ctx.weight_low) and np.all(layer.weight<=ctx.weight_high) and np.all(layer.bias>=ctx.bias_low) and np.all(layer.bias<=ctx.bias_high),'Hidden parameters outside fixed trust box'
    T,H=ctx.lower.shape;Z=len(ctx.slots);E=len(ctx.stream.events);N=Z+2*T*H
    def membrane(t,j):return Z+t*H+j
    def spike(t,j):return Z+T*H+t*H+j
    er=[];ec=[];ev=[];rhs=[]
    for e in range(E):
        r=len(rhs);rhs.append(1.)
        for q,(event,line,t) in enumerate(ctx.slots):
            if event==e:er.append(r);ec.append(q);ev.append(1.)
    bytime=[[] for _ in range(T)]
    for q,(event,line,t) in enumerate(ctx.slots):bytime[t].append((q,line))
    for t in range(T):
        for j in range(H):
            r=len(rhs);rhs.append(float(layer.bias[j]));er.append(r);ec.append(membrane(t,j));ev.append(1.)
            if t:er.extend([r,r]);ec.extend([membrane(t-1,j),spike(t-1,j)]);ev.extend([-ctx.beta,ctx.theta])
            for q,line in bytime[t]:er.append(r);ec.append(q);ev.append(-float(layer.weight[j,line]))
    ir=[];ic=[];iv=[];ineq=[]
    for columns in ctx.capacities:
        r=len(ineq);ineq.append(1.)
        for q in columns:ir.append(r);ic.append(q);iv.append(1.)
    bounds=[(0.,1.) for _ in range(Z)]+[(float(l),float(u)) for l,u in zip(ctx.lower.flat,ctx.upper.flat)]+[(0.,1.) for _ in range(T*H)]
    for t in range(T):
        for j in range(H):
            l,u=ctx.lower[t,j],ctx.upper[t,j];si=spike(t,j);mi=membrane(t,j)
            if u<ctx.theta:bounds[si]=(0.,0.)
            elif l>=ctx.theta:bounds[si]=(1.,1.)
            else:
                # Closed convex-hull inequalities include the hard-step graph.
                r=len(ineq);ineq.append(ctx.theta);ir.extend([r,r]);ic.extend([mi,si]);iv.extend([1.,-float(up(u-ctx.theta))])
                r=len(ineq);ineq.append(float(-l));ir.extend([r,r]);ic.extend([mi,si]);iv.extend([-1.,float(down(ctx.theta-l))])
    Aeq=coo_matrix((ev,(er,ec)),shape=(len(rhs),N)).tocsr();Aub=coo_matrix((iv,(ir,ic)),shape=(len(ineq),N)).tocsr();c=np.zeros(N);c[Z+T*H:]=np.tile(m.readout_weight[target]-m.readout_weight[competitor],T);constant=float(m.readout_bias[target]-m.readout_bias[competitor])
    return {'Aeq':Aeq,'beq':np.asarray(rhs),'Aub':Aub,'bub':np.asarray(ineq),'bounds':np.asarray(bounds),'c':c,'constant':constant,'Z':Z,'E':E,'T':T,'H':H}

def matrix_digest(p):
    h=hashlib.sha256()
    for key in ['Aeq','Aub']:
        a=p[key]
        for v in [np.asarray(a.shape,dtype=np.int64),a.indptr,a.indices,a.data]:h.update(np.ascontiguousarray(v).tobytes())
    for key in ['beq','bub','bounds','c']:h.update(np.ascontiguousarray(p[key]).tobytes())
    h.update(np.asarray(p['constant'],dtype=np.float64).tobytes());return h.hexdigest()

def solve(tm,ctx,target,competitor,solver='highs-ipm',tolerance=1e-8,time_limit=30.):
    p=assemble(tm,ctx,target,competitor);bounds=p['bounds'];res=linprog(p['c'],A_ub=p['Aub'],b_ub=p['bub'],A_eq=p['Aeq'],b_eq=p['beq'],bounds=bounds,method=solver,options={'primal_feasibility_tolerance':tolerance,'dual_feasibility_tolerance':tolerance,'time_limit':time_limit,'threads':1})
    if not res.success:raise ArithmeticError(f'LP solve failed: {res.status} {res.message}')
    x=res.x;eq=res.eqlin.marginals;ineq=res.ineqlin.marginals;lb=res.lower.marginals;ub=res.upper.marginals
    residual=p['c']-p['Aeq'].T@eq-p['Aub'].T@ineq-lb-ub;dual=float(p['beq']@eq+p['bub']@ineq+bounds[:,0]@lb+bounds[:,1]@ub)
    record={'margin':float(res.fun+p['constant']),'objective_without_bias':float(res.fun),'dual_objective_without_bias':dual,'primal_dual_gap':float(res.fun-dual),'max_equality_residual':float(np.max(np.abs(p['Aeq']@x-p['beq']),initial=0)),'max_inequality_violation':float(np.max(p['Aub']@x-p['bub'],initial=0)),'max_bound_violation':float(max(np.max(bounds[:,0]-x,initial=0),np.max(x-bounds[:,1],initial=0))),'max_stationarity_residual':float(np.max(np.abs(residual),initial=0)),'matrix_sha256':matrix_digest(p),'variables':len(x),'equality_constraints':len(eq),'inequality_constraints':len(ineq),'iterations':int(res.nit)}
    assert all(record[k]<=1e-6 for k in ['max_equality_residual','max_inequality_violation','max_bound_violation','max_stationarity_residual']) and abs(record['primal_dual_gap'])<=1e-5
    return record,p,res

def envelope_margin(tm,ctx,target,competitor,solver='highs-ipm',tolerance=1e-8,time_limit=30.):
    record,p,res=solve(tm,ctx,target,competitor,solver,tolerance,time_limit);T,H,Z,E=p['T'],p['H'],p['Z'],p['E'];ref=tm.readout_weight;counts=ref.new_tensor(res.x[Z+T*H:].reshape(T,H).sum(0));inputs=np.zeros((T,ctx.stream.n_lines))
    for q,(event,line,t) in enumerate(ctx.slots):inputs[t,line]+=res.x[q]
    inputs=ref.new_tensor(inputs);dual=ref.new_tensor(res.eqlin.marginals[E:].reshape(T,H));layer=tm.layers[0]
    # Local LP value derivative with fixed envelopes and stopped optimal primal/dual.
    expression=(tm.readout_weight[target]-tm.readout_weight[competitor])@counts+tm.readout_bias[target]-tm.readout_bias[competitor]+(dual*(inputs@layer.weight.T+layer.bias)).sum()
    value=ref.new_tensor(record['margin'])+(expression-expression.detach())
    return value,record,p,res


def select_competitor(tm,ctx,target):
    """Pick the worst of all K-1 margins in the fixed membrane-induced count box."""
    m=numpy_snapshot(tm);lo=(ctx.lower>=ctx.theta).sum(0);hi=(ctx.upper>=ctx.theta).sum(0)
    margins={}
    for k in range(m.n_classes):
        if k==target:continue
        d=m.readout_weight[target]-m.readout_weight[k]
        margins[k]=float(m.readout_bias[target]-m.readout_bias[k]+np.where(d>=0,d*lo,d*hi).sum())
    return min(margins,key=margins.get),margins
