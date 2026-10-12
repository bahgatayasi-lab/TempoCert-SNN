"""Exact boundary controls; no performance tuning or benchmark outcomes."""
import argparse,time
from scrown_adapter import *
def validate(out):
    out=Path(out);out.mkdir(exist_ok=True);started=time.monotonic();points=0
    # Affine extrema occur at interval endpoints or at the threshold's one-sided limits.
    for l,u in [(F(-2),F(0)),(F(1),F(1)),(F(1),F(3)),(F(-1),F(1)),(F(0),F(3)),(F(-2),F(2))]:
        low,high=fire(l,u,F(1))
        for a,b,spike in [(l,min(u,F(1)),0),(max(l,F(1)),u,1)]:
            if a>b or (spike==0 and l>=1) or (spike==1 and u<1):continue
            for v in (a,b):
                assert low[0]*v+low[1]<=spike<=high[0]*v+high[1];points+=1
    schedules=0;details=[]
    for c in read(ROOT/'Verifier/frozen_inputs/frozen_controls.json'):
        path=out/'control_models'/c['name']/'model.json';dump(path,c['model']);m=load_model(path);st=stream_of_case(c)
        y=max(range(m.n_classes),key=lambda k:(trace(m,st.to_dense())[3][k],-k));ctx=make_context(m,st,c['epsilon'],0.)
        aff={k:affine(c,ctx,y,k)[:2] for k in range(m.n_classes) if k!=y};support={k:None for k in aff};n=0
        for sc in enumerate_legal_schedules(st,c['epsilon'],max_schedules=10000):
            dense=apply_schedule(st,sc,c['epsilon']);mem,spikes,_,scores=trace(m,dense)
            for t,row in enumerate(mem):
                for j,v in enumerate(row):
                    l,u=f(ctx.lower[t,j]),f(ctx.upper[t,j]);assert l<=v<=u
                    low,high=fire(l,u,f(c['model']['layers'][0]['theta']));assert low[0]*v+low[1]<=spikes[t][j]<=high[0]*v+high[1]
            for k,(bias,cost) in aff.items():
                val=sum((cost[t][l]*int(dense[t,l]) for t in range(c['horizon']) for l in range(c['lines'])),F(0))
                assert bias+val<=scores[y]-scores[k];support[k]=val if support[k] is None else min(support[k],val)
            n+=1
        for k,(_,cost) in aff.items():assert transport(c,cost)==support[k]
        details.append({'name':c['name'],'schedules':n});schedules+=n
    assert schedules==218
    result={'status':'passed','controls':6,'control_schedules':schedules,'endpoint_checks':points,'details':details,'seconds':time.monotonic()-started,'note':'The sixth non-dyadic control is evaluated using exact readout subtraction; all six controls are trajectory checks here.'}
    dump(out/'controls.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);validate(p.parse_args().output)
