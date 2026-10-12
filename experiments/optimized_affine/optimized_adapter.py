"""Exact finite-grid coordinate ascent for a matched soft-reset affine adapter.
This is not the published S-CROWN implementation and is not globally optimal.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'Frozen_Confirmation'))
import scrown_adapter as base
from scrown_adapter import read,dump,f,transport,load_model,stream_of_case,trace,make_context,box,enumerate_legal_schedules,apply_schedule

def envelopes(l,u,theta,a,b):
    l,u,theta,a,b=map(F,(l,u,theta,a,b))
    assert l<=u and 0<=a<=1 and 0<=b<=1
    if u<theta:return (F(0),F(0)),(F(0),F(0))
    if l>=theta:return (F(0),F(1)),(F(0),F(1))
    lower=(a/(u-theta),-a*theta/(u-theta)) if u>theta else (F(0),F(0))
    upper=(b/(theta-l),1-b-b*l/(theta-l))
    return lower,upper

def initialize(c,ctx):
    th=f(c['model']['layers'][0]['theta']);T,H=ctx.lower.shape;params={};coords=[]
    for t in reversed(range(T)):
        for j in range(H):
            l,u=f(ctx.lower[t,j]),f(ctx.upper[t,j]);a,b=(F(0),F(1)) if u-th<=th-l else (F(1),F(0))
            params[t,j,0]=a;params[t,j,1]=b
            if l<th<=u:
                if u>th:coords.append((t,j,0))
                coords.append((t,j,1))
    return params,coords

def affine(c,ctx,y,k,params):
    T,L=c['horizon'],c['lines'];lay=c['model']['layers'][0];H=len(lay['bias'])
    weights=[[f(w) for w in row] for row in lay['weight']];beta,th=f(lay['beta']),f(lay['theta'])
    original=[f(a)-f(b) for a,b in zip(c['model']['readout_weight'][y],c['model']['readout_weight'][k])]
    sp=original.copy();mem=[F(0)]*H;cost=[[F(0)]*L for _ in range(T)];bias=f(c['model']['readout_bias'][y])-f(c['model']['readout_bias'][k])
    for t in reversed(range(T)):
        current=[]
        for j in range(H):
            lo,hi=envelopes(f(ctx.lower[t,j]),f(ctx.upper[t,j]),th,params[t,j,0],params[t,j,1])
            slope,offset=lo if sp[j]>=0 else hi
            a=mem[j]+sp[j]*slope;bias+=sp[j]*offset+a*f(lay['bias'][j]);current.append(a)
            for l in range(L):cost[t][l]+=a*weights[j][l]
        mem=[beta*a for a in current];sp=[original[j]-th*a for j,a in enumerate(current)]
    return bias,cost

def run(out):
    out=Path(out);out.mkdir(exist_ok=False);cfg=read(ROOT/'protocol.json');start=time.monotonic();deadline=start+cfg['optimization_parent_seconds'];cases=read(ROOT/'Frozen_Confirmation/Verifier/frozen_inputs/frozen_cases.json');rows=[]
    dump(out/'protocol.json',cfg)
    for c in cases:
        if time.monotonic()>deadline:break
        begin=time.monotonic();mp=out/'models'/c['name']/'model.json';dump(mp,c['model']);m=load_model(mp);st=stream_of_case(c);scores=trace(m,st.to_dense())[3];y=max(range(len(scores)),key=lambda k:(scores[k],-k));ctx=make_context(m,st,c['epsilon'],0.);fallback=box(m,y,ctx);setup=time.monotonic()-begin;pairs={};elapsed=0.
        for k in range(len(scores)):
            if k==y:continue
            ts=time.monotonic();params,coords=initialize(c,ctx);bias,cost=affine(c,ctx,y,k,params);initial=bias+transport(c,cost);best=initial;logs=[];complete=True
            for coord in coords:
                current=params[coord];winner=current
                for v in map(F,cfg['grid']):
                    if v==current:continue
                    if time.monotonic()>deadline:complete=False;break
                    params[coord]=v;b,co=affine(c,ctx,y,k,params);value=b+transport(c,co)
                    logs.append({'coordinate':list(coord),'candidate':str(v),'raw_bound':str(value),'accepted':value>best})
                    if value>best:best=value;winner=v;bias,cost=b,co
                params[coord]=winner
                if not complete:break
            # Recompute the final form from the recorded incumbent.
            bias,cost=affine(c,ctx,y,k,params);assert bias+transport(c,cost)==best and best>=initial
            elapsed+=time.monotonic()-ts
            pairs[str(k)]={'initial_raw':str(initial),'optimized_raw':str(best),'bound':str(max(best,fallback[str(k)])),'count_box':str(fallback[str(k)]),'bias':str(bias),'cost':[[str(v) for v in row] for row in cost],'parameters':[[*key,str(v)] for key,v in sorted(params.items())],'candidate_log':logs,'evaluations':1+len(logs),'completed_sweep':complete}
        rows.append({'name':c['name'],'target':y,'envelope_lower':ctx.lower.tolist(),'envelope_upper':ctx.upper.tolist(),'pairs':pairs,'lower':str(min(F(p['bound']) for p in pairs.values())),'method_seconds':setup+elapsed,'setup_seconds':setup})
        dump(out/'records.json',rows);print(c['name'],float(F(rows[-1]['lower'])),flush=True)
    dump(out/'runtime.json',{'seconds':time.monotonic()-start,'recorded_cases':len(rows),'complete':len(rows)==32 and all(p['completed_sweep'] for r in rows for p in r['pairs'].values()),'oracle_in_producer':False})

def audit(out,reference):
    out,reference=Path(out),Path(reference);cfg=read(ROOT/'protocol.json');start=time.monotonic();rows=read(out/'records.json');cases={c['name']:c for c in read(ROOT/'Frozen_Confirmation/Verifier/frozen_inputs/frozen_cases.json')};lp={r['name']:r for r in read(reference/'lp/records.json')};fixed={r['name']:r for r in read(reference/'adapter/records.json')};schedules=0
    assert len(rows)==len(cases)==32 and {r['name'] for r in rows}==set(cases)
    for r in rows:
        c=cases[r['name']];m=load_model(out/'models'/c['name']/'model.json');st=stream_of_case(c);ctx=make_context(m,st,c['epsilon'],0.);forms={};mins={k:None for k in r['pairs']};support={k:None for k in r['pairs']}
        assert r['target']==lp[c['name']]['target']
        for k,p in r['pairs'].items():
            params={(t,j,side):F(v) for t,j,side,v in p['parameters']};b,co=affine(c,ctx,r['target'],int(k),params);assert str(b)==p['bias'] and [[str(v) for v in row] for row in co]==p['cost'];forms[k]=(b,co,params)
            assert F(p['initial_raw'])==F(fixed[c['name']]['pairs'][k]['raw_transport'])
            assert F(p['bound'])>=F(fixed[c['name']]['pairs'][k]['transport'])
        for sc in enumerate_legal_schedules(st,c['epsilon'],max_schedules=10000):
            if time.monotonic()-start>cfg['audit_parent_seconds']:raise TimeoutError('Audit budget')
            dense=apply_schedule(st,sc,c['epsilon']);mem,spikes,_,scores=trace(m,dense)
            for k,(b,co,params) in forms.items():
                for t,mr in enumerate(mem):
                    for j,v in enumerate(mr):
                        l,u=f(ctx.lower[t,j]),f(ctx.upper[t,j]);assert l<=v<=u
                        low,high=envelopes(l,u,f(c['model']['layers'][0]['theta']),params[t,j,0],params[t,j,1]);assert low[0]*v+low[1]<=spikes[t][j]<=high[0]*v+high[1]
                value=sum((v*int(dense[t,l]) for t,row in enumerate(co) for l,v in enumerate(row)),F(0));margin=scores[r['target']]-scores[int(k)]
                assert b+value<=margin and F(r['pairs'][k]['bound'])<=margin
                mins[k]=margin if mins[k] is None else min(mins[k],margin);support[k]=value if support[k] is None else min(support[k],value)
            schedules+=1
        assert min(mins.values())==F(lp[c['name']]['exact_global'])
        for k,p in r['pairs'].items():assert F(p['optimized_raw'])==F(p['bias'])+support[k]
    methods=read(reference/'confirmation_summary.json')['methods']
    methods['optimized_transport']={'certificates':sum(F(r['lower'])>0 for r in rows),'mean_true_gap':sum(float(F(lp[r['name']]['exact_global'])-F(r['lower'])) for r in rows)/32,'total_standalone_seconds':sum(r['method_seconds'] for r in rows),'invalid_bounds':0}
    summary={'status':'passed','cases':32,'exact_schedules':schedules,'invalid_bounds':0,'methods':methods,'optimization_complete':read(out/'runtime.json')['complete'],'evaluations':sum(p['evaluations'] for r in rows for p in r['pairs'].values()),'new_independent_models':0,'published_full_SCROWN_reproduction':False,'globally_optimal_slopes':False,'training':False,'audit_seconds':time.monotonic()-start}
    dump(out/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','audit']);p.add_argument('--output',required=True);p.add_argument('--reference');a=p.parse_args()
    run(a.output) if a.action=='run' else audit(a.output,a.reference)
