"""Batched readout supports over frozen verified count covers.

Torch values guide optimization; outward NumPy verification issues certificates.
"""
from dataclasses import dataclass
import numpy as np
import torch
from tempocert_snn.bounds.cached_readout import _check_model,hidden_fingerprint

@dataclass
class Family:
    indices:torch.Tensor
    vectors:torch.Tensor
    valid_vectors:torch.Tensor
    valid_cases:torch.Tensor

    def margin(self,d,bias,row_ids,shared=True):
        ids=torch.as_tensor(row_ids,dtype=torch.long);idx=self.indices[ids]
        weights=torch.gather(d[:,None,:].expand(-1,idx.shape[1],-1),2,idx)
        dots=(self.vectors[ids]*weights[:,None,:,None,:]).sum(-1)
        group=dots.masked_fill(~self.valid_vectors[ids],float('inf')).amin(-1)
        if shared:value=group.sum(-1).masked_fill(~self.valid_cases[ids],float('inf')).amin(-1)
        else:value=group.masked_fill(~self.valid_cases[ids][:,:,None],float('inf')).amin(1).sum(-1)
        return bias+value


def compile_family(covers,*,max_cells):
    n=len(covers);C=max(map(len,covers));G=max(len(gs) for cover in covers for gs in cover);K=max(len(g.vectors) for cover in covers for gs in cover for g in gs);W=max(len(g.neurons) for cover in covers for gs in cover for g in gs)
    cells=n*C*G*K*W
    if cells>max_cells:return None,dict(status='cell_limit',coefficient_cells=cells)
    indices=torch.zeros((n,G,W),dtype=torch.long);vectors=torch.zeros((n,C,G,K,W),dtype=torch.float64);valid=torch.zeros((n,C,G,K),dtype=torch.bool);cases=torch.zeros((n,C),dtype=torch.bool)
    for i,cover in enumerate(covers):
        for c,groups in enumerate(cover):
            cases[i,c]=True
            for j,g in enumerate(groups):
                if c and tuple(g.neurons)!=tuple(cover[0][j].neurons):raise ValueError('case partition changed')
                indices[i,j,:len(g.neurons)]=torch.tensor(g.neurons)
                vectors[i,c,j,:len(g.vectors),:len(g.neurons)]=torch.tensor(g.vectors,dtype=torch.float64);valid[i,c,j,:len(g.vectors)]=True
            # A missing padded group has exactly one zero-cost vector.
            valid[i,c,len(groups):,0]=True
    return Family(indices,vectors,valid,cases),dict(status='complete',coefficient_cells=cells,stored_bytes=sum(t.numel()*t.element_size() for t in [indices,vectors,valid,cases]))

@dataclass
class CompiledPortfolio:
    hidden_sha256:str
    baseline_cache:object
    baseline:Family
    joint:list
    shared:list
    metadata:list

    def margin(self,model,row_ids,labels,*,mode='shared'):
        _check_model(model,self.baseline_cache)
        if mode not in ['shared','independent']:raise ValueError('support mode')
        y=torch.tensor(labels,dtype=torch.long);d=model.readout_weight[y]-model.readout_weight[1-y];bias=model.readout_bias[y]-model.readout_bias[1-y]
        candidates=[self.baseline.margin(d,bias,row_ids)]
        candidates += [f.margin(d,bias,row_ids) for f in self.joint]
        candidates += [f.margin(d,bias,row_ids,shared=mode=='shared') for f in self.shared]
        result=torch.stack(candidates).amax(0)
        if not bool(torch.isfinite(result).all()):raise FloatingPointError('nonfinite support')
        return dict(training_margin=result,is_certificate=False,scope='readout-only optimization over verified frozen count enclosures')


def compile_portfolio(bases,joints,shared,*,max_cells=2000000):
    if not bases or len({b.hidden_sha256 for b in bases})!=1:raise ValueError('one frozen backbone required')
    baseline,meta=compile_family([[b.prefix_groups] for b in bases],max_cells=max_cells)
    if baseline is None:raise ValueError('baseline compilation exceeds cell limit')
    metadata=[dict(family='baseline',**meta)];jf=[];sf=[]
    for kind,source,dest in [('joint',joints,jf),('shared',shared,sf)]:
        for budget,covers in sorted(source.items()):
            if len(covers)!=len(bases):raise ValueError('cache row alignment')
            f,meta=compile_family(covers,max_cells=max_cells);metadata.append(dict(family=kind,budget=budget,**meta))
            if f is not None:dest.append(f)
    return CompiledPortfolio(bases[0].hidden_sha256,bases[0],baseline,jf,sf,metadata)
