"""Readout-only support over immutable, outward-verified count enclosures.

No event schedule enumeration is used to construct the training cache. Counts
come from Phase 2A intervals and fixed disjoint Phase 2B prefix groups. Hidden
parameters must remain identical to those used for cache construction.
"""
from dataclasses import dataclass,asdict
import hashlib,itertools,json,math
import numpy as np
import torch
from tempocert_snn.models.lif import SoftResetLIFClassifier
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.training.harness import numpy_snapshot
from tempocert_snn.bounds.polynomial_transport import polynomial_transport_bound,down,sub
from tempocert_snn.bounds.prefix_correlation import prefix_group_bound,select_lines,_count_contribution


@dataclass(frozen=True)
class CountGroup:
    neurons:tuple
    vectors:tuple
    source:str


@dataclass(frozen=True)
class ReadoutCache:
    hidden_sha256:str
    horizon:int
    n_lines:int
    epsilon:int
    events:tuple
    width:int
    interval_groups:tuple
    prefix_groups:tuple
    tracked_lines:tuple
    work:int
    fallback_groups:int

    def payload(self):return asdict(self)

    def digest(self):
        return hashlib.sha256(json.dumps(self.payload(),sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def encoded(self):return dict(payload=self.payload(),sha256=self.digest())


def hidden_fingerprint(model):
    if isinstance(model,TorchSoftResetLIFClassifier):model=numpy_snapshot(model)
    if not isinstance(model,SoftResetLIFClassifier) or len(model.layers)!=1 or model.n_classes!=2:
        raise ValueError('single-layer binary frozen-feature model required')
    h=hashlib.sha256(str((model.input_features,model.layers[0].out_features,model.n_classes)).encode())
    for l in model.layers:
        for a in [l.weight,l.bias,np.array([l.beta,l.theta])]:h.update(np.asarray(a,dtype=np.float64).tobytes())
    return h.hexdigest()


def decode_cache(encoded):
    p=encoded['payload']
    def groups(values):return tuple(CountGroup(tuple(g['neurons']),tuple(tuple(v) for v in g['vectors']),g['source']) for g in values)
    c=ReadoutCache(p['hidden_sha256'],p['horizon'],p['n_lines'],p['epsilon'],tuple(tuple(e) for e in p['events']),
        p['width'],groups(p['interval_groups']),groups(p['prefix_groups']),tuple(p['tracked_lines']),p['work'],p['fallback_groups'])
    if c.digest()!=encoded['sha256']:raise ValueError('cache integrity mismatch')
    _validate_structure(c)
    return c


def _validate_structure(cache):
    for groups in [cache.interval_groups,cache.prefix_groups]:
        used=[]
        for g in groups:
            if not 1<=len(g.neurons)<=2 or not g.vectors:raise ValueError('invalid count group')
            used.extend(g.neurons)
            if any(len(v)!=len(g.neurons) or any(type(c) is not int or not 0<=c<=cache.horizon for c in v) for v in g.vectors):
                raise ValueError('invalid count vectors')
        if sorted(used)!=list(range(cache.width)):raise ValueError('groups must partition all hidden neurons')


def _corners(neurons,lo,hi):
    return tuple(itertools.product(*[sorted({int(lo[j]),int(hi[j])}) for j in neurons]))


def build_readout_cache(model,stream,epsilon,*,max_work=200000,max_boxes=10000):
    if isinstance(model,TorchSoftResetLIFClassifier):model=numpy_snapshot(model)
    fingerprint=hidden_fingerprint(model)
    if stream.n_lines!=model.input_features:raise ValueError('input dimension')
    if any(type(v) is not int or v<1 for v in [max_work,max_boxes]):raise ValueError('budgets')
    base=polynomial_transport_bound(model,stream,epsilon,0)
    if base['status']!='complete':raise RuntimeError('base count enclosure unavailable')
    lo=np.asarray(base['count_lower'],dtype=int);hi=np.asarray(base['count_upper'],dtype=int);H=len(lo)
    independent=tuple(CountGroup((j,),_corners([j],lo,hi),'interval_corners') for j in range(H))
    d=model.readout_weight[0]-model.readout_weight[1]
    variable=[j for j in range(H) if lo[j]<hi[j]]
    order=lambda ids:sorted(ids,key=lambda j:(-abs(float(d[j]))*(hi[j]-lo[j]),j))
    pos=order([j for j in variable if d[j]>=0]);neg=order([j for j in variable if d[j]<0]);partitions=[]
    # Fixed heuristic: pair important opposite readout signs first. Selection
    # quality does not affect validity, and is frozen before optimization.
    while pos and neg:partitions.append(tuple(sorted((pos.pop(0),neg.pop(0)))))
    remaining=order(pos+neg)
    while remaining:partitions.append(tuple(sorted(remaining[:2])));remaining=remaining[2:]
    partitions.extend((j,) for j in range(H) if lo[j]==hi[j])
    tracked=tuple(select_lines(model,stream));groups=[];spent=0;fallback=0
    for g in partitions:
        vectors=_corners(g,lo,hi);source='interval_corners'
        if any(lo[j]<hi[j] for j in g) and spent<max_work:
            r=prefix_group_bound(model,stream,epsilon,0,list(g),list(tracked),boxes_per_key=4,
                max_work=max_work-spent,max_boxes=max_boxes)
            spent+=r['work']
            if r['status']=='complete':
                vectors=tuple(tuple(int(v) for v in c) for c in r['count_vectors']
                    if all(lo[j]<=v<=hi[j] for j,v in zip(g,c)))
                if not vectors:raise AssertionError('inconsistent sound count enclosures')
                source='prefix_complete'
            else:fallback+=1
        elif any(lo[j]<hi[j] for j in g):fallback+=1
        groups.append(CountGroup(g,vectors,source))
    cache=ReadoutCache(fingerprint,stream.horizon,stream.n_lines,epsilon,tuple((e.line,e.time) for e in stream.events),
        H,independent,tuple(groups),tracked,spent,fallback)
    _validate_structure(cache)
    return cache


def _check_model(model,cache):
    if hidden_fingerprint(model)!=cache.hidden_sha256:raise ValueError('stale count cache: hidden parameters changed')
    if isinstance(model,TorchSoftResetLIFClassifier):
        if model.readout_weight.dtype!=torch.float64 or model.readout_weight.device.type!='cpu':raise ValueError('CPU float64 only')
        if any(p.requires_grad for l in model.layers for p in l.parameters()):raise ValueError('hidden parameters must be frozen')


def torch_cached_readout_margin(model,cache,target,*,mode='prefix'):
    if not isinstance(model,TorchSoftResetLIFClassifier):raise ValueError('Torch model required')
    _check_model(model,cache)
    if type(target) is not int or target not in (0,1):raise ValueError('target')
    if mode not in ('interval','prefix'):raise ValueError('mode')
    d=model.readout_weight[target]-model.readout_weight[1-target]
    groups=cache.prefix_groups if mode=='prefix' else cache.interval_groups
    contributions=[]
    for g in groups:
        vectors=d.new_tensor(g.vectors)
        contributions.append((vectors@d[list(g.neurons)]).min())
    margin=torch.stack(contributions).sum()+model.readout_bias[target]-model.readout_bias[1-target]
    if not bool(torch.isfinite(margin)):raise FloatingPointError('nonfinite training margin')
    return dict(status='complete',training_margin=margin,is_certificate=False,mode=mode,
        scope='readout-only gradient with frozen verified count enclosures')


def cached_readout_bound(model,cache,target,*,mode='prefix',guard=1e-9):
    _check_model(model,cache)
    if isinstance(model,TorchSoftResetLIFClassifier):model=numpy_snapshot(model)
    if type(target) is not int or target not in (0,1) or mode not in ('interval','prefix'):raise ValueError('target/mode')
    if not math.isfinite(guard) or guard<=0:raise ValueError('guard')
    groups=cache.prefix_groups if mode=='prefix' else cache.interval_groups
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            margin=float(sub((model.readout_bias[target],)*2,(model.readout_bias[1-target],)*2)[0])
            for g in groups:
                value=min(_count_contribution(model,list(g.neurons),v,target,1-target) for v in g.vectors)
                margin=float(down(margin+value))
            if not math.isfinite(margin):raise FloatingPointError('nonfinite certificate margin')
    except FloatingPointError as e:
        return dict(status='numerical_failure',lower_margin=None,certified=False,reason=str(e))
    return dict(status='complete',lower_margin=margin,certified=margin>guard,mode=mode,
        arithmetic='outward-rounded exact-real stored binary64 parameters',fallback_groups=cache.fallback_groups)
