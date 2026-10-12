"""New exact-real SMT adapter, not an unchanged published implementation."""
import argparse,json,time,sys,subprocess,hashlib,platform
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import z3 as z
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'Verifier/scripts'),str(ROOT/'Verifier/src')]
from tiny_exact_cases import trace,stream_of_case
from phase6a_methods import load_model
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial')
    q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def rat(v):
    f=F(v) if isinstance(v,F) else F(float(v));return z.RealVal(f'{f.numerator}/{f.denominator}')
def frac(v):
    v=z.simplify(v);return F(v.numerator_as_long(),v.denominator_as_long())
def model(case,folder):
    p=Path(folder)/'model.json';dump(p,case['model']);return load_model(p)
def encode(c):
    T,L=c['horizon'],c['lines'];lay=c['model']['layers'][0];H=len(lay['bias']);slots={};con=[]
    for e,(_,t) in enumerate(c['events']):
        bs=[]
        for d in range(max(0,t-c['epsilon']),min(T,t+c['epsilon']+1)):
            b=z.Bool(f'e{e}_d{d}');slots[e,d]=b;bs.append((b,1))
        con.append(z.PbEq(bs,1))
    x=[]
    for t in range(T):
        row=[]
        for l in range(L):
            bs=[b for (e,d),b in slots.items() if d==t and c['events'][e][0]==l]
            if bs:con.append(z.PbLe([(b,1) for b in bs],1))
            row.append(z.Sum([z.If(b,1,0) for b in bs]) if bs else z.IntVal(0))
        x.append(row)
    u=[[z.Real(f'u{t}_{j}') for j in range(H)] for t in range(T)]
    s=[[z.Bool(f's{t}_{j}') for j in range(H)] for t in range(T)]
    for t in range(T):
        for j in range(H):
            old=u[t-1][j] if t else rat(0);prev=z.If(s[t-1][j],1,0) if t else z.IntVal(0)
            con.extend([u[t][j]==rat(lay['beta'])*old+z.Sum([rat(lay['weight'][j][l])*x[t][l] for l in range(L)])+rat(lay['bias'][j])-rat(lay['theta'])*prev,
                        s[t][j]==(u[t][j]>=rat(lay['theta']))])
    counts=[z.Sum([z.If(s[t][j],1,0) for t in range(T)]) for j in range(H)]
    logits=[rat(b)+z.Sum([rat(w)*n for w,n in zip(row,counts)]) for row,b in zip(c['model']['readout_weight'],c['model']['readout_bias'])]
    return con,slots,u,s,logits
def target(c,m):
    st=stream_of_case(c);sc=next(enumerate_legal_schedules(st,0));scores=trace(m,apply_schedule(st,sc,0))[3]
    return max(range(len(scores)),key=lambda k:(scores[k],-k))
def validate(out):
    start=time.monotonic();deadline=start+read(ROOT/'protocol.json')['validation_seconds'];rows=[]
    cases=read(ROOT/'Verifier/frozen_inputs/frozen_cases.json');controls=read(ROOT/'Verifier/frozen_inputs/frozen_controls.json')
    for c in cases+controls[:5]:
        m=model(c,Path(out)/'validation_models'/c['name']);con,slots,u,s,logits=encode(c);st=stream_of_case(c);legal=set();count=0
        hard=z.And(con)
        for sc in enumerate_legal_schedules(st,c['epsilon'],max_schedules=10000):
            if time.monotonic()>deadline:raise TimeoutError('Validation budget exhausted')
            ds=tuple(t+sh for (_,t),sh in zip(c['events'],sc.shifts));legal.add(ds)
            mem,spikes,_,scores=trace(m,apply_schedule(st,sc,c['epsilon']))
            sub=[(b,z.BoolVal(ds[e]==d)) for (e,d),b in slots.items()]
            sub.extend((u[t][j],rat(v)) for t,row in enumerate(mem) for j,v in enumerate(row))
            sub.extend((s[t][j],z.BoolVal(bool(v))) for t,row in enumerate(spikes) for j,v in enumerate(row))
            assert z.is_true(z.simplify(z.substitute(hard,*sub))),c['name']
            assert [frac(z.substitute(v,*sub)) for v in logits]==scores
            count+=1
        choices=[range(max(0,t-c['epsilon']),min(c['horizon'],t+c['epsilon']+1)) for _,t in c['events']]
        expected={ds for ds in product(*choices) if len({(c['events'][e][0],d) for e,d in enumerate(ds)})==len(ds)}
        assert expected==legal
        rows.append(dict(name=c['name'],schedules=count,embedding_pass=True,schedule_set_match=True));print('VALIDATED',c['name'],count,flush=True)
    a,b=controls[5]['model']['readout_weight'][0][0],controls[5]['model']['readout_weight'][1][0]
    assert F(float(a-b))!=F(float(a))-F(float(b))
    assert frac(rat(a)-rat(b))==F(float(a))-F(float(b))
    dump(Path(out)/'validation.json',dict(status='passed',cases=rows,utility_schedules=sum(r['schedules'] for r in rows[:32]),control_schedules=sum(r['schedules'] for r in rows[32:]),controls=6,seconds=time.monotonic()-start,
         subtraction_control='LP rejection premise detected; SMT exact subtraction preserved',limitations='Finite checks by the same assistant; not independent universal proof.'))
def worker(cp,rp):
    start=time.monotonic();c=read(cp);m=model(c,Path(rp).parent/'models'/c['name']);y=target(c,m);con,slots,u,s,logits=encode(c)
    solver=z.Solver();solver.set(timeout=10000);solver.add(con);solver.add(z.Or([logits[y]-v<=0 for k,v in enumerate(logits) if k!=y]))
    build=time.monotonic()-start;t=time.monotonic();ans=solver.check();solve=time.monotonic()-t
    r=dict(name=c['name'],target=y,status=str(ans),build_seconds=build,solve_seconds=solve,total_seconds=time.monotonic()-start)
    if ans==z.sat:
        sol=solver.model();ds=[]
        for e in range(len(c['events'])):
            choices=[d for (ee,d),b in slots.items() if ee==e and z.is_true(sol.eval(b,model_completion=True))];assert len(choices)==1;ds.append(choices[0])
        shifts=tuple(d-t for d,(_,t) in zip(ds,c['events']));st=stream_of_case(c)
        sc=next(sc for sc in enumerate_legal_schedules(st,c['epsilon'],max_schedules=10000) if sc.shifts==shifts)
        scores=trace(m,apply_schedule(st,sc,c['epsilon']))[3];pairs={str(k):str(scores[y]-v) for k,v in enumerate(scores) if k!=y}
        assert min(map(F,pairs.values()))<=0
        r.update(destinations=ds,pair_margins=pairs,witness_replayed=True)
    elif ans==z.unknown:r['reason']=solver.reason_unknown()
    dump(rp,r)
def measure(out):
    out=Path(out);assert read(out/'validation.json')['status']=='passed';cases=read(ROOT/'Verifier/frozen_inputs/frozen_cases.json');cfg=read(ROOT/'protocol.json');start=time.monotonic();deadline=start+cfg['measurement_seconds'];rows=[]
    for c in cases:
        cp=out/'inputs'/f"{c['name']}.json";rp=out/'symbolic_cases'/f"{c['name']}.json";dump(cp,c);begin=time.monotonic();remaining=deadline-begin
        if remaining<=0:r=dict(name=c['name'],status='not_started_budget',target=None)
        else:
            try:
                run=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker','--case',str(cp),'--result',str(rp)],capture_output=True,text=True,timeout=min(cfg['query_seconds'],remaining))
                if run.returncode:raise RuntimeError(run.stderr[-2000:])
                r=read(rp)
            except subprocess.TimeoutExpired:r=dict(name=c['name'],status='timeout',target=None)
            except Exception as e:r=dict(name=c['name'],status='error',error=str(e),target=None)
        r['parent_end_to_end_seconds']=time.monotonic()-begin;rows.append(r);dump(out/'symbolic_records.json',rows);print('SMT',c['name'],r['status'],flush=True)
    dump(out/'symbolic_runtime.json',dict(seconds=time.monotonic()-start,expected_cases=32,query_seconds=10,measurement_seconds=600,optional_margin_task=False,python=platform.python_version(),z3=z.get_version_string(),platform=platform.platform(),cpu=platform.processor()))
def compare(out):
    out=Path(out);rows=read(out/'symbolic_records.json');lp=read(out/'lp/records.json');audit=read(out/'lp/audit.json');assert audit['status']=='passed';exact={r['name']:r for r in lp};paired=[]
    assert len(rows)==32 and len({r['name'] for r in rows})==32
    for r in rows:
        p=exact.get(r['name']);assert p and p['exact_global'] is not None,'Incomplete LP oracle';truth=F(p['exact_global'])>0
        if r['status']=='unsat':assert truth,'Invalid SMT decision'
        elif r['status']=='sat':assert not truth and r['witness_replayed'],'Invalid SMT witness'
        if r.get('target') is not None:assert r['target']==p['target']
        paired.append(dict(name=r['name'],exact_robust=truth,symbolic_status=r['status'],smt_seconds=r['parent_end_to_end_seconds'],lp_lower=p['lower'],lp_method_seconds=p['method_seconds']))
    summary=dict(expected_cases=32,symbolic_robust=sum(r['status']=='unsat' for r in rows),symbolic_attacked=sum(r['status']=='sat' for r in rows),symbolic_unresolved=sum(r['status'] not in ('sat','unsat') for r in rows),invalid_symbolic_decisions=0,invalid_lp_bounds=audit['invalid_bounds'],lp=read(out/'lp/summary.json'),symbolic_runtime=read(out/'symbolic_runtime.json'),lp_runtime=read(out/'lp/runtime.json'),
                 status='MATCHED_ADAPTER_COMPARISON_COMPLETE' if all(r['status'] in ('sat','unsat') for r in rows) else 'INCONCLUSIVE_SYMBOLIC_INCOMPLETE',exposed_cases=True,new_independent_cases=0,independent_review=False,published_code_reproduction=False,publication_ready=False,
                 caveat='New SMT adapter, not unchanged published verifier. Exact decisions versus LP lower bounds; validation/audit excluded from production timings.')
    dump(out/'paired_comparison.json',paired);dump(out/'comparison_summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['validate','measure','compare','worker']);p.add_argument('--output');p.add_argument('--case');p.add_argument('--result');a=p.parse_args()
    if a.action=='worker':worker(a.case,a.result)
    else:globals()[a.action](a.output)
