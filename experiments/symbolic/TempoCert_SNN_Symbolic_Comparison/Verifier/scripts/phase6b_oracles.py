"""Multiclass exact-real integer oracles; separate from immutable binary code."""
from fractions import Fraction as F
import numpy as np

def scale_values(values):
    values = [float(v) for v in values]
    ratios = [v.as_integer_ratio() for v in values]
    power = max(d.bit_length()-1 for _, d in ratios)
    return [n << (power-(d.bit_length()-1)) for n,d in ratios], 1 << power

class MulticlassDyadicOracle:
    def __init__(self, model):
        if len(model.layers) != 1: raise ValueError('One LIF layer required.')
        self.model=model;l=model.layers[0];self.width=l.out_features;self.lines=l.in_features
        values,den=scale_values([*l.weight.flat,*l.bias,l.theta]);self.theta=values[-1]
        self.weights=[values[j*self.lines:(j+1)*self.lines] for j in range(self.width)]
        self.bias=values[self.width*self.lines:-1]
        self.beta,bd=float(l.beta).as_integer_ratio();self.bp=bd.bit_length()-1;self.drives={}
        values,self.rd=scale_values([*model.readout_weight.flat,*model.readout_bias])
        self.rw=[values[j*self.width:(j+1)*self.width] for j in range(model.n_classes)]
        self.rb=values[model.n_classes*self.width:]
    def simulate(self,dense,target):
        x=np.asarray(dense)
        if x.ndim!=2 or x.shape[1]!=self.lines or len(x)==0 or not np.all((x==0)|(x==1)) or type(target)!=int or not 0<=target<self.model.n_classes:
            raise ValueError('Binary time-major input and valid target required.')
        u=[0]*self.width;previous=[0]*self.width;counts=[0]*self.width;shift=0
        for row in x:
            key=tuple(map(int,row));drive=self.drives.get(key)
            if drive is None:
                drive=[b+sum(w*v for w,v in zip(ww,key)) for ww,b in zip(self.weights,self.bias)]
                # Bound memory across a full development cohort.
                if len(self.drives)<8192:self.drives[key]=drive
            shift+=self.bp;threshold=self.theta<<shift
            u=[self.beta*v+((d-self.theta*s)<<shift) for v,d,s in zip(u,drive,previous)]
            previous=[int(v>=threshold) for v in u];counts=[a+b for a,b in zip(counts,previous)]
        logits=[b+sum(w*n for w,n in zip(row,counts)) for row,b in zip(self.rw,self.rb)]
        prediction=max(range(len(logits)),key=lambda k:logits[k]) # Lowest index wins ties.
        margin=F(min(logits[target]-v for k,v in enumerate(logits) if k!=target),self.rd)
        return dict(counts=counts,prediction=prediction,margin=str(margin))

class MulticlassLinearOracle:
    """Block-sum linear model; exact capacitated retiming over all competitors."""
    def __init__(self,state):
        self.T=state['horizon'];self.L=state['lines'];self.block=state['block'];self.K=len(state['bias'])
        w=np.asarray(state['weight'],dtype=float);b=np.asarray(state['bias'],dtype=float)
        if self.T%self.block or w.shape!=(self.K,(self.T//self.block)*self.L) or self.K<2 or not np.isfinite(w).all() or not np.isfinite(b).all():raise ValueError('Linear state shape.')
        flat,self.den=scale_values([*w.flat,*b]);D=w.shape[1]
        self.w=[flat[k*D:(k+1)*D] for k in range(self.K)];self.b=flat[self.K*D:]
    def simulate(self,dense,target):
        x=np.asarray(dense)
        if x.shape!=(self.T,self.L) or not np.all((x==0)|(x==1)) or not 0<=target<self.K:raise ValueError('Linear input.')
        counts=x.reshape(self.T//self.block,self.block,self.L).sum(axis=1).astype(int).ravel().tolist()
        logits=[b+sum(w*n for w,n in zip(row,counts)) for row,b in zip(self.w,self.b)]
        return dict(prediction=max(range(self.K),key=lambda k:logits[k]),margin=str(F(min(logits[target]-v for k,v in enumerate(logits) if k!=target),self.den)))
    def minimum(self,stream,epsilon,target):
        if stream.horizon!=self.T or stream.n_lines!=self.L or type(epsilon)!=int or epsilon<0 or not 0<=target<self.K:raise ValueError('Linear threat.')
        line_times=[sorted(e.time for e in stream.events if e.line==l) for l in range(self.L)]
        margins=[]
        for k in range(self.K):
            if k==target:continue
            total=self.b[target]-self.b[k]
            for l,times in enumerate(line_times):
                costs=[self.w[target][(t//self.block)*self.L+l]-self.w[k][(t//self.block)*self.L+l] for t in range(self.T)]
                if self.block==self.T or epsilon==0:
                    total+=sum(costs[t] for t in times);continue
                prev=[None]*self.T
                for rank,t in enumerate(times):
                    cur=[None]*self.T;best=None
                    for slot in range(self.T):
                        if rank and slot and prev[slot-1] is not None:
                            best=prev[slot-1] if best is None else min(best,prev[slot-1])
                        if max(0,t-epsilon)<=slot<=min(self.T-1,t+epsilon):
                            if rank==0:cur[slot]=costs[slot]
                            elif best is not None:cur[slot]=best+costs[slot]
                    prev=cur
                if times:total+=min(v for v in prev if v is not None)
            margins.append(F(total,self.den))
        return min(margins)
