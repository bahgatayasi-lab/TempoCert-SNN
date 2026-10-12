"""Fixed suites, sound covering partitions and paired engineering metrics."""
from itertools import product
from fractions import Fraction as F
import numpy as np
from scipy.sparse import csr_matrix,vstack
from phase6b_common import ROOT,read
from phase6a_methods import model_dict,load_model
from tiny_exact_cases import cases,stream_of_case,trace
from tempocert_snn.models.lif import LIFLayer,SoftResetLIFClassifier
from multiclass_lp import make_context,assemble

METHODS=['A0','A1','A2','A3','A4']
def suite(c):
    old=cases(dict(seed=c['legacy_seed'],random_cases=20))
    for v in old:v['cohort']='legacy_development';v['factors']=None
    new=[]
    for T,H,E,signed,seed in product([4,8],[2,4],[2,4],[False,True],c['seeds']):
        rng=np.random.default_rng(np.random.SeedSequence([seed,T,H,E,int(signed)]))
        cells=rng.choice(2*T,size=E,replace=False);events=sorted([[int(v%2),int(v//2)] for v in cells]);w=rng.integers(-4 if signed else 0,17,size=(H,2))/16.;b=rng.integers(-2,5,size=H)/16.;rw=rng.integers(-8,9,size=(3,H))/8.;rb=rng.integers(-4,5,size=3)/8.
        m=SoftResetLIFClassifier((LIFLayer(w,b,.875,1.),),rw,rb)
        new.append(dict(name=f'factor_T{T}_H{H}_E{E}_S{int(signed)}_{seed}',horizon=T,lines=2,events=events,model=model_dict(m),cohort='new_factorial',factors=dict(T=T,H=H,events=E,signed=signed,seed=seed)))
    assert len(old)==24 and len(new)==64
    return old+new

def setup(case,path,c):
    m=load_model(path);stream=stream_of_case(case);nom=trace(m,stream.to_dense());target=max(range(m.n_classes),key=lambda k:nom[3][k]);ctx=make_context(m,stream,c['epsilon'],0.);ps={str(k):assemble(m,ctx,target,k) for k in range(m.n_classes) if k!=target}
    for k,p in ps.items():
        assert F(float(p['constant']))==F(float(m.readout_bias[target]))-F(float(m.readout_bias[int(k)]))
        for j in range(p['H']):assert F(float(p['c'][p['Z']+p['T']*p['H']+j]))==F(float(m.readout_weight[target,j]))-F(float(m.readout_weight[int(k),j]))
    return m,stream,target,ctx,ps

def box(m,target,ctx):
    lo=(ctx.lower>=ctx.theta).sum(0);hi=(ctx.upper>=ctx.theta).sum(0);out={}
    for k in range(m.n_classes):
        if k==target:continue
        d=[F(float(m.readout_weight[target,j]))-F(float(m.readout_weight[k,j])) for j in range(len(lo))];out[str(k)]=F(float(m.readout_bias[target]))-F(float(m.readout_bias[k]))+sum((v*int(lo[j] if v>=0 else hi[j]) for j,v in enumerate(d)),F(0))
    return out

def selection(ctx):
    groups={e:[] for e in range(len(ctx.stream.events))}
    for i,(e,line,t) in enumerate(ctx.slots):groups[e].append(i)
    candidates=[e for e,g in groups.items() if len(g)>1];event=min(candidates,key=lambda e:(-len(groups[e]),e)) if candidates else None
    spikes=[(t,j) for t in range(len(ctx.lower)) for j in range(ctx.lower.shape[1]) if ctx.lower[t,j]<ctx.theta<=ctx.upper[t,j]]
    spike=min(spikes,key=lambda v:(-float(ctx.upper[v]-ctx.lower[v]),v[0],v[1])) if spikes else None
    return dict(event=event,event_slots=groups[event] if event is not None else [],spike=list(spike) if spike else None)

def branches(p,ctx,sel,kind):
    if kind=='event':
        children=[]
        for chosen in sel['event_slots']:
            q=dict(p);q['bounds']=p['bounds'].copy()
            for slot in sel['event_slots']:q['bounds'][slot]=[int(slot==chosen)]*2
            children.append((str(ctx.slots[chosen][2]),q))
        return children
    if sel['spike'] is None:return []
    t,j=sel['spike'];si=p['Z']+p['T']*p['H']+t*p['H']+j;mi=p['Z']+t*p['H']+j;children=[]
    for value in [0,1]:
        q=dict(p);q['bounds']=p['bounds'].copy();q['bounds'][si]=[value]*2;row=np.zeros(len(p['c']));row[mi]=1 if value==0 else -1
        q['Aub']=vstack([p['Aub'],csr_matrix(row[None,:])],format='csr');q['bub']=np.r_[p['bub'],ctx.theta if value==0 else -ctx.theta];children.append((str(value),q))
    return children

def summarize(records,c):
    groups={}
    for name in ['legacy_development','new_factorial','all']:
        rr=[r for r in records if name=='all' or r['cohort']==name];expected=88 if name=='all' else (64 if name=='new_factorial' else 24);exact=[r for r in rr if r.get('exact_global') is not None];method={}
        for arm in METHODS:
            method[arm]=dict(certificates=sum(F(r['lower'][arm])>0 for r in exact),mean_true_gap=float(np.mean([float(F(r['exact_global'])-F(r['lower'][arm])) for r in exact])) if exact else None,mean_verification_seconds=float(np.mean([r['method_seconds'][arm] for r in exact])) if exact else None,false_positives=sum(F(r['lower'][arm])>0 and F(r['exact_global'])<=0 for r in exact),improved_over_A2=sum(F(r['lower'][arm])-F(r['lower']['A2'])>F(1,1000000) for r in exact))
        groups[name]=dict(expected=expected,recorded=len(rr),exact_completed=len(exact),all_requested_solves_successful=sum(r['complete'] for r in rr),completion_rate=sum(r['complete'] for r in rr)/expected,exact_strictly_robust=sum(F(r['exact_global'])>0 for r in exact),methods=method)
    new=groups['new_factorial'];qualify=[];signals={}
    for arm in ['A3','A4']:
        a2=new['methods']['A2'];v=new['methods'][arm];gap=a2['mean_true_gap'];reduction=(gap-v['mean_true_gap'])/gap if gap is not None and gap>0 else None;ratio=v['mean_verification_seconds']/a2['mean_verification_seconds'] if a2['mean_verification_seconds'] else None
        good=new['completion_rate']>=c['minimum_completion'] and reduction is not None and reduction>=c['minimum_gap_reduction'] and ratio is not None and ratio<=c['maximum_time_ratio'] and all(x['false_positives']==0 for x in new['methods'].values())
        signals[arm]=dict(gap_reduction_fraction=reduction,cumulative_time_ratio=ratio,engineering_eligible=good,additional_certificates=v['certificates']-a2['certificates'])
        if good:qualify.append(arm)
    selected=min(qualify,key=lambda arm:(new['methods'][arm]['mean_verification_seconds'],-new['methods'][arm]['certificates'],0 if arm=='A3' else 1)) if qualify else None
    return dict(status='complete' if len(records)==88 and all(r.get('exact_global') is not None for r in records) else 'incomplete',groups=groups,engineering_signals=signals,selected_arm=selected,decision='PROVISIONAL_BLOCK_B_ELIGIBLE_PENDING_AUDIT' if selected else 'STOP_BRANCHING_VARIANT_NO_BLOCK_B',independent_audit_required=True,training_performed=False,holdout=False,novelty_established=False,timing_limitations='Cumulative standalone method cost, excluding exact oracle and audit. Tiny-instance ratios are hardware-sensitive; no computation-matched claim.')
