"""S-CROWN-style firing/back-substitution with explicit soft-reset adaptation.
No published implementation is reproduced unchanged. All affine arithmetic is exact.
"""
import sys,json,time,argparse,hashlib,platform
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'Verifier/scripts'),str(ROOT/'Verifier/src')]
from phase6a_methods import load_model
from tiny_exact_cases import stream_of_case,trace
from multiclass_lp import make_context
from block_a_common import box
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def f(v):return F(float(v))
def fire(l,u,theta):
    """Return exact lower/upper (slope,intercept), including threshold equality."""
    l,u,theta=map(F,(l,u,theta));assert l<=u
    if u<theta:return (F(0),F(0)),(F(0),F(0))
    if l>=theta:return (F(0),F(1)),(F(0),F(1))
    if u-theta<=theta-l:return (F(0),F(0)),(1/(theta-l),-l/(theta-l))
    return (1/(u-theta),-theta/(u-theta)),(F(0),F(1))
def transport(c,cost):
    """Sorted equal-window unit-event DP; no trajectory or outcome enumeration."""
    total=F(0)
    for line in range(c['lines']):
        times=sorted(t for l,t in c['events'] if l==line);states={-1:F(0)}
        for t in times:
            nxt={}
            for d in range(max(0,t-c['epsilon']),min(c['horizon'],t+c['epsilon']+1)):
                possible=[value for last,value in states.items() if last<d]
                if possible:nxt[d]=min(possible)+cost[d][line]
            states=nxt;assert states,'No legal schedule'
        total+=min(states.values())
    return total
def occupancy_bounds(c):
    T,L=c['horizon'],c['lines'];lo=[];hi=[]
    for t in range(T):
        low=[];high=[]
        for l in range(L):
            cost=[[F(int(tt==t and ll==l)) for ll in range(L)] for tt in range(T)]
            low.append(transport(c,cost));high.append(-transport(c,[[-v for v in row] for row in cost]))
        lo.append(low);hi.append(high)
    return lo,hi
def affine(c,ctx,y,k):
    T,L=c['horizon'],c['lines'];lay=c['model']['layers'][0];H=len(lay['bias'])
    weights=[[f(w) for w in row] for row in lay['weight']];beta,theta=f(lay['beta']),f(lay['theta'])
    original=[f(a)-f(b) for a,b in zip(c['model']['readout_weight'][y],c['model']['readout_weight'][k])]
    sp=original.copy();mem=[F(0)]*H;cost=[[F(0)]*L for _ in range(T)];bias=f(c['model']['readout_bias'][y])-f(c['model']['readout_bias'][k]);steps=[]
    for t in reversed(range(T)):
        current=[]
        for j in range(H):
            low,high=fire(f(ctx.lower[t,j]),f(ctx.upper[t,j]),theta)
            slope,offset=low if sp[j]>=0 else high
            a=mem[j]+sp[j]*slope;bias+=sp[j]*offset+a*f(lay['bias'][j]);current.append(a)
            for l in range(L):cost[t][l]+=a*weights[j][l]
        steps.append(dict(time=t,spike_coefficients=list(map(str,sp)),membrane_coefficients=list(map(str,mem))))
        mem=[beta*a for a in current];sp=[original[j]-theta*a for j,a in enumerate(current)]
    # The remaining initial states are zero, so no further constant contribution.
    return bias,cost,steps
def run(out):
    out=Path(out);out.mkdir(exist_ok=False);start=time.monotonic();c=read(ROOT/'protocol.json');cases=read(ROOT/'Verifier/frozen_inputs/frozen_cases.json');rows=[]
    dump(out/'cases_before_outcomes.json',cases);dump(out/'protocol.json',c)
    for case in cases:
        if time.monotonic()-start>=c['producer_seconds']:break
        begin=time.monotonic();path=out/'models'/case['name']/'model.json';dump(path,case['model']);m=load_model(path);st=stream_of_case(case);scores=trace(m,st.to_dense())[3];y=max(range(len(scores)),key=lambda k:(scores[k],-k))
        ctx=make_context(m,st,case['epsilon'],0.);fallback=box(m,y,ctx);lo,hi=occupancy_bounds(case);setup=time.monotonic()-begin;pairs={};back_seconds=box_seconds=transport_seconds=0.
        for k in range(len(scores)):
            if k==y:continue
            t=time.monotonic();bias,cost,steps=affine(case,ctx,y,k);back_seconds+=time.monotonic()-t
            t=time.monotonic();b=bias+sum((v*(lo[tt][ll] if v>=0 else hi[tt][ll]) for tt,row in enumerate(cost) for ll,v in enumerate(row)),F(0));box_seconds+=time.monotonic()-t
            t=time.monotonic();d=bias+transport(case,cost);transport_seconds+=time.monotonic()-t
            assert d>=b
            pairs[str(k)]=dict(bias=str(bias),cost=[[str(v) for v in row] for row in cost],backward_steps=steps,raw_box=str(b),raw_transport=str(d),count_box=str(fallback[str(k)]),box=max(b,fallback[str(k)]),transport=max(d,fallback[str(k)]))
        lower={a:str(min(p[a] for p in pairs.values())) for a in ['box','transport']}
        for pair in pairs.values():
            for a in ['box','transport']:pair[a]=str(pair[a])
        r=dict(name=case['name'],target=y,envelope_lower=ctx.lower.tolist(),envelope_upper=ctx.upper.tolist(),occupancy_lower=[[str(v) for v in row] for row in lo],occupancy_upper=[[str(v) for v in row] for row in hi],pairs=pairs,lower=lower,
               method_seconds={'box':setup+back_seconds+box_seconds,'transport':setup+back_seconds+transport_seconds},stage_seconds={'setup':setup,'back_substitution':back_seconds,'box_support':box_seconds,'transport_support':transport_seconds})
        rows.append(r);dump(out/'records.json',rows);print(case['name'],[round(float(F(lower[a])),5) for a in ['box','transport']],flush=True)
    dump(out/'records.json',rows);dump(out/'runtime.json',dict(seconds=time.monotonic()-start,recorded_cases=len(rows),expected_cases=32,python=platform.python_version(),numpy=__import__('numpy').__version__,scipy=__import__('scipy').__version__,oracle_in_producer=False))
def audit(out,lp):
    out=Path(out);start=time.monotonic();deadline=start+read(ROOT/'protocol.json')['audit_seconds'];rows=read(out/'records.json');cases={c['name']:c for c in read(ROOT/'Verifier/frozen_inputs/frozen_cases.json')};reference={r['name']:r for r in read(Path(lp)/'records.json')};schedules=0
    assert len(rows)==32 and {r['name'] for r in rows}==set(cases)
    for r in rows:
        c=cases[r['name']];m=load_model(out/'models'/c['name']/'model.json');st=stream_of_case(c);exact={k:None for k in r['pairs']};support={k:None for k in r['pairs']}
        for sc in enumerate_legal_schedules(st,c['epsilon'],max_schedules=10000):
            if time.monotonic()>deadline:raise TimeoutError('Fixed audit budget')
            dense=apply_schedule(st,sc,c['epsilon']);mem,spikes,_,scores=trace(m,dense)
            for t,row in enumerate(mem):
                for j,v in enumerate(row):
                    l,u=f(r['envelope_lower'][t][j]),f(r['envelope_upper'][t][j]);assert l<=v<=u
                    low,high=fire(l,u,f(c['model']['layers'][0]['theta']));assert low[0]*v+low[1]<=spikes[t][j]<=high[0]*v+high[1]
            for k,p in r['pairs'].items():
                value=sum((F(v)*int(dense[t,l]) for t,row in enumerate(p['cost']) for l,v in enumerate(row)),F(0));margin=scores[r['target']]-scores[int(k)]
                assert F(p['bias'])+value<=margin
                assert all(F(p[a])<=margin for a in ['box','transport'])
                exact[k]=margin if exact[k] is None else min(exact[k],margin);support[k]=value if support[k] is None else min(support[k],value)
            schedules+=1
        assert r['target']==reference[r['name']]['target']
        assert min(exact.values())==F(reference[r['name']]['exact_global'])
        for k,p in r['pairs'].items():assert F(p['raw_transport'])==F(p['bias'])+support[k]
    assert schedules==sum(r['expected_schedules'] for r in reference.values())
    methods={}
    for arm in ['box','transport']:
        methods[arm]=dict(certificates=sum(F(r['lower'][arm])>0 for r in rows),mean_true_gap=sum(float(F(reference[r['name']]['exact_global'])-F(r['lower'][arm])) for r in rows)/32,
                          total_standalone_seconds=sum(r['method_seconds'][arm] for r in rows),invalid_bounds=0)
    for arm in ['R0','R1','R2']:
        methods[arm]=dict(certificates=sum(F(r['lower'][arm])>0 for r in reference.values()),mean_true_gap=sum(float(F(r['exact_global'])-F(r['lower'][arm])) for r in reference.values())/32,total_standalone_seconds=sum(r['method_seconds'][arm] for r in reference.values()))
    result=dict(status='passed',expected_cases=32,recorded_cases=32,exact_schedules=schedules,invalid_bounds=0,seconds=time.monotonic()-start,methods=methods,new_independent_cases=0,new_constructed_models=32,external_replication=False,published_code_reproduction=False,optimized_slopes=False,training_performed=False,publication_ready=False)
    dump(out/'audit.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','audit']);p.add_argument('--output',required=True);p.add_argument('--lp');a=p.parse_args()
    if a.action=='run':run(a.output)
    else:audit(a.output,a.lp)
