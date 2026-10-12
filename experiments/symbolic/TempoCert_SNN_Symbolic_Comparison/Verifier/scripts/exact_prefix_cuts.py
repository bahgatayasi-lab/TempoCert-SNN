"""Target-free integer prefix-count cuts with exact corrected dual bounds."""
from fractions import Fraction as F
from math import ceil,floor
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack
from multiclass_lp import matrix_digest


def fraction(v):
    if not np.isfinite(v):raise ArithmeticError('Nonfinite certificate coefficient.')
    return F(float(v))


def dual_bound(p,equality_dual,inequality_dual):
    """Exact bounded-domain Lagrangian bound, valid for approximate duals."""
    eq=[fraction(v) for v in equality_dual]
    ub=[min(F(0),fraction(v)) for v in inequality_dual]
    assert len(eq)==len(p['beq']) and len(ub)==len(p['bub'])
    residual=[fraction(v) for v in p['c']]
    total=sum((v*fraction(b) for v,b in zip(eq,p['beq'])),F(0))+sum((v*fraction(b) for v,b in zip(ub,p['bub'])),F(0))
    for matrix,multipliers in [(p['Aeq'],eq),(p['Aub'],ub)]:
        matrix=matrix.tocsr()
        for row,multiplier in enumerate(multipliers):
            for k in range(matrix.indptr[row],matrix.indptr[row+1]):
                residual[int(matrix.indices[k])]-=multiplier*fraction(matrix.data[k])
    total+=sum((min(r*fraction(lo),r*fraction(hi)) for r,(lo,hi) in zip(residual,p['bounds'])),F(0))
    return total+fraction(p['constant'])


def solve_problem(p,seconds=10):
    result=linprog(p['c'],A_ub=p['Aub'],b_ub=p['bub'],A_eq=p['Aeq'],b_eq=p['beq'],bounds=p['bounds'],method='highs-ipm',options={'time_limit':seconds,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1})
    if not result.success:raise ArithmeticError(f'LP failed: {result.status} {result.message}')
    x=result.x
    residuals=dict(equality=float(np.max(np.abs(p['Aeq']@x-p['beq']),initial=0)),inequality=float(np.max(p['Aub']@x-p['bub'],initial=0)),bounds=float(max(np.max(p['bounds'][:,0]-x,initial=0),np.max(x-p['bounds'][:,1],initial=0))))
    assert all(v<=1e-6 for v in residuals.values())
    eq=result.eqlin.marginals.tolist();ub=result.ineqlin.marginals.tolist()
    lower=dual_bound(p,eq,ub)
    spikes=x[p['Z']+p['T']*p['H']:];assignments=x[:p['Z']]
    primal_diagnostics=dict(fractional_spike_variables=int(np.sum((spikes>1e-7)&(spikes<1-1e-7))),fractional_assignment_variables=int(np.sum((assignments>1e-7)&(assignments<1-1e-7))),numerical_primal_not_exact_witness=True)
    return dict(primal_diagnostics=primal_diagnostics,numerical_margin=float(result.fun+p['constant']),exact_dual_lower=str(lower),equality_dual=eq,inequality_dual=ub,matrix_sha256=matrix_digest(p),residuals=residuals)


def prefix_problem(p,neuron,prefix,sign):
    q=dict(p);objective=np.zeros_like(p['c']);offset=p['Z']+p['T']*p['H']
    for t in range(prefix):objective[offset+t*p['H']+neuron]=sign
    q['c']=objective;q['constant']=0.;return q


def make_cuts(p,seconds=10):
    """Bounds are computed from LP duals only, never from enumeration results."""
    records=[]
    for prefix in sorted({(p['T']+1)//2,p['T']}):
        for neuron in range(p['H']):
            minimum=solve_problem(prefix_problem(p,neuron,prefix,1),seconds)
            negative_maximum=solve_problem(prefix_problem(p,neuron,prefix,-1),seconds)
            lower=max(0,ceil(F(minimum['exact_dual_lower'])))
            upper=min(prefix,floor(-F(negative_maximum['exact_dual_lower'])))
            assert 0<=lower<=upper<=prefix
            records.append(dict(prefix=prefix,neuron=neuron,lower=lower,upper=upper,min_certificate=minimum,negative_max_certificate=negative_maximum))
    return records


def add_cuts(p,records):
    q=dict(p);rows=[];rhs=[];N=len(p['c']);offset=p['Z']+p['T']*p['H']
    for r in records:
        row=np.zeros(N)
        for t in range(r['prefix']):row[offset+t*p['H']+r['neuron']]=1.
        rows.extend([row,-row]);rhs.extend([r['upper'],-r['lower']])
    q['Aub']=vstack([p['Aub'],csr_matrix(np.array(rows))],format='csr');q['bub']=np.concatenate([p['bub'],np.array(rhs,dtype=float)]);return q


def exact_feasible(p,point):
    assert len(point)==len(p['c'])
    for value,(lo,hi) in zip(point,p['bounds']):assert fraction(lo)<=value<=fraction(hi)
    for matrix,rhs,equality in [(p['Aeq'],p['beq'],True),(p['Aub'],p['bub'],False)]:
        matrix=matrix.tocsr()
        for row,b in enumerate(rhs):
            value=sum((fraction(matrix.data[k])*point[int(matrix.indices[k])] for k in range(matrix.indptr[row],matrix.indptr[row+1])),F(0))
            assert value==fraction(b) if equality else value<=fraction(b)
