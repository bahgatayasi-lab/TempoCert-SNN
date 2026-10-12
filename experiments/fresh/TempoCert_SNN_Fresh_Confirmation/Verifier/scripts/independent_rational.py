"""Independent COO dual correction and rational forward simulator."""
from fractions import Fraction as F
from multiclass_lp import matrix_digest
def corrected(p,r):
    assert r['matrix_sha256']==matrix_digest(p)
    lam=list(map(lambda x:F(float(x)),r['equality_dual']));mu=[min(F(0),F(float(x))) for x in r['inequality_dual']]
    assert len(lam)==len(p['beq']) and len(mu)==len(p['bub'])
    residual=[F(float(x)) for x in p['c']];value=F(float(p['constant']))
    # This implementation traverses nonzeros in COO rather than the producer's CSR rows.
    for A,rhs,multipliers in [(p['Aeq'],p['beq'],lam),(p['Aub'],p['bub'],mu)]:
        value+=sum((m*F(float(b)) for m,b in zip(multipliers,rhs)),F(0))
        a=A.tocoo()
        for i,j,v in zip(a.row,a.col,a.data):residual[j]-=multipliers[i]*F(float(v))
    for v,(lo,hi) in zip(residual,p['bounds']):value+=v*F(float(lo if v>=0 else hi))
    assert value==F(r['exact_dual_lower']);return value

def rational_trace(m,x):
    l=m.layers[0];state=[F(0)]*l.out_features;previous=[0]*l.out_features;us=[];ss=[]
    for t in range(len(x)):
        next_state=[]
        for j in range(l.out_features):
            v=F(float(l.beta))*state[j]+F(float(l.bias[j]))-F(float(l.theta))*previous[j]
            for k in range(l.in_features):v+=F(float(l.weight[j,k]))*int(x[t,k])
            next_state.append(v)
        state=next_state;previous=[1 if v>=F(float(l.theta)) else 0 for v in state];us.append(state[:]);ss.append(previous[:])
    counts=[sum(s[j] for s in ss) for j in range(l.out_features)]
    logits=[F(float(m.readout_bias[k]))+sum((F(float(m.readout_weight[k,j]))*counts[j] for j in range(l.out_features)),F(0)) for k in range(m.n_classes)]
    return us,ss,counts,logits
