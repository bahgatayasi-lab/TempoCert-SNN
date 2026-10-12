"""Binary-output bounded pair refinement with exact matching on <=12 neurons."""
from functools import lru_cache
import itertools
import numpy as np
import torch
from tempocert_snn.bounds.discrete_count_dp import discrete_count_bound
from tempocert_snn.bounds.disjunctive_group_dp import disjunctive_group_count_bound
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier


def optimal_disjoint_pairs(neurons,gains):
    """Exact maximum sum of nonnegative gains on a small candidate graph."""
    neurons=list(neurons)
    if len(neurons)>12 or len(set(neurons))!=len(neurons):raise ValueError('at most 12 distinct neurons')
    edges={tuple(sorted(g)):float(v) for g,v in gains.items()}
    if any(len(g)!=2 or g[0]==g[1] or not set(g)<=set(neurons) or not np.isfinite(v) or v<0 for g,v in edges.items()):raise ValueError('invalid edge')
    @lru_cache(None)
    def solve(mask):
        if not mask:return 0.,()
        i=(mask&-mask).bit_length()-1;rest=mask^(1<<i)
        best=solve(rest)
        for j in range(i+1,len(neurons)):
            if not rest>>j&1:continue
            pair=tuple(sorted((neurons[i],neurons[j])))
            gain=edges.get(pair,0.)
            if gain<=0:continue
            v,sol=solve(rest^(1<<j))
            if v+gain>best[0]:best=(v+gain,sol+(pair,))
        return best
    gain,pairs=solve((1<<len(neurons))-1)
    return dict(gain=gain,pairs=[list(p) for p in pairs],matching_states=solve.cache_info().currsize)


def refine_disjunctive_pairs(model,stream,epsilon,target_class,*,caps=(1,2,4),max_neurons=12,
                             max_work=500000,max_states=10000,guard=1e-9):
    if model.n_classes!=2:raise ValueError('Phase 1I exact pair selection supports binary outputs only')
    if type(max_neurons) is not int or not 1<=max_neurons<=12:raise ValueError('max_neurons')
    if any(type(v) is not int or not 1<=v<=16 for v in caps) or not caps or tuple(sorted(set(caps)))!=tuple(caps):raise ValueError('caps')
    if any(type(v) is not int or v<1 for v in (max_work,max_states)):raise ValueError('budgets')
    base=discrete_count_bound(model,stream,epsilon,target_class,guard=guard)
    if base['status']!='complete':return dict(status='base_budget_exhausted',lower_margin=None,certified=False)
    R=model.readout_weight.detach().cpu().numpy();other=1-target_class
    d=R[target_class]-R[other];lo=np.array(base['count_lower']);hi=np.array(base['count_upper'])
    contrib=np.maximum(d,0)*lo+np.minimum(d,0)*hi
    variable=np.flatnonzero(lo<hi).tolist()
    chosen=sorted(variable,key=lambda i:(-float(abs(d[i])*(hi[i]-lo[i])),i))[:max_neurons]
    pairs=list(itertools.combinations(chosen,2));gains={};records=[];stages=[];work=0
    for cap in caps:
        completed=0
        for g in pairs:
            if work>=max_work:break
            sub=TorchSoftResetLIFClassifier(model.input_features,[2],2,[float(model.layers[0].beta)],[float(model.layers[0].theta)])
            with torch.no_grad():
                sub.layers[0].weight.copy_(model.layers[0].weight[list(g)].cpu())
                sub.layers[0].bias.copy_(model.layers[0].bias[list(g)].cpu())
                sub.readout_weight.copy_(model.readout_weight[:,list(g)].cpu())
            r=disjunctive_group_count_bound(sub,stream,epsilon,target_class,groups=[[0,1]],
                boxes_per_key=cap,max_states=max_states,max_work=max_work-work,guard=guard)
            work+=r.get('work',0)
            rec=dict(neurons=list(g),cap=cap,status=r['status'],pair_lower=r['lower_margin'],work=r.get('work',0),peak_boxes=r.get('peak_states'))
            if r['status']=='complete':
                completed+=1;gain=max(0.,r['lower_margin']-float(contrib[list(g)].sum()))
                key=tuple(sorted(g));gains[key]=max(gains.get(key,0.),gain);rec['gain']=gain
            records.append(rec)
        selection=optimal_disjoint_pairs(chosen,gains)
        margin=base['lower_margin']+selection['gain']
        stages.append(dict(cap=cap,lower_margin=margin,certified=margin>guard,completed_pairs=completed,
            stage_complete=completed==len(pairs),selection=selection,total_work=work))
    final=stages[-1]['lower_margin']
    return dict(status='complete_bound',lower_margin=final,certified=final>guard,base=base,
        variable_neurons=variable,selected_neurons=chosen,all_variables_included=len(chosen)==len(variable),
        pair_records=records,stages=stages,work=work,search_complete=all(s['stage_complete'] for s in stages))
