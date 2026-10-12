"""Single bounded matched pilot. Exact outcomes never choose cuts/models."""
import argparse, platform, time, traceback
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from phase6b_common import ROOT, read, dump, check_manifest
from count_obbt_common import suite, setup, box, cut_record, with_cuts, value, summarize, ARMS
from exact_prefix_cuts import solve_problem, prefix_problem, exact_feasible
from tiny_exact_cases import trace, feasible_vector, independent_rasters
from phase6b_oracles import MulticlassDyadicOracle
from tempocert_snn.threat.retiming import enumerate_legal_schedules, apply_schedule

def run(output):
    check_manifest();out=Path(output)
    if out.exists():raise FileExistsError('Output must be new; do not replace a run.')
    out.mkdir(parents=True);c=read(ROOT/'configs/count_obbt.json');ss=suite(c)
    dump(out/'configuration.json',c);dump(out/'cases_before_outcomes.json',ss)
    dump(out/'source_manifest.json',read(ROOT/'SOURCE_SHA256.json'))
    dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__,torch_required=False))
    start=time.monotonic();calls=0;records=[];interrupted=None
    def budget():return time.monotonic()-start>=c['total_seconds']
    def solve(p,fallback):
        nonlocal calls
        if budget() or calls>=c['max_lp_calls']:
            return dict(status='fallback',reason='predefined_global_budget',retained_lower=str(fallback),seconds=0.,attempted=False)
        calls+=1;begin=time.monotonic()
        try:
            r=solve_problem(p,min(c['lp_seconds'],max(.001,c['total_seconds']-(begin-start))))
            r.update(status='solved',seconds=time.monotonic()-begin,attempted=True);return r
        except Exception as e:
            return dict(status='fallback',reason=type(e).__name__+': '+str(e),retained_lower=str(fallback),seconds=time.monotonic()-begin,attempted=True)
    try:
        for case in ss:
            if budget():break
            dest=out/'cases'/case['name'];dump(dest/'model.json',case['model'])
            t=time.monotonic();m,stream,target,ctx,ps=setup(case,dest/'model.json',c);base=next(iter(ps.values()));fallback=box(m,target,ctx);setup_s=time.monotonic()-t
            selection=[dict(prefix=p,neuron=j) for p in sorted({(base['T']+1)//2,base['T']}) for j in range(base['H'])]
            dump(dest/'selection_before_lp.json',selection)
            t=time.monotonic();root={k:solve(p,fallback[k]) for k,p in ps.items()};b0={k:max(fallback[k],value(r)) for k,r in root.items()};root_s=time.monotonic()-t
            t=time.monotonic();cuts=[]
            for s in selection:
                p=s['prefix'];j=s['neuron'];low=int((ctx.lower[:p,j]>=ctx.theta).sum());high=int((ctx.upper[:p,j]>=ctx.theta).sum())
                l=solve(prefix_problem(base,j,p,1),F(low));u=solve(prefix_problem(base,j,p,-1),F(-high))
                cuts.append(cut_record(p,j,low,high,value(l),value(u),l,u))
            aux_s=time.monotonic()-t;final={};arms={'R0':b0};stage={};problems={}
            for a in ['R1','R2']:
                t=time.monotonic();problems[a]={k:with_cuts(p,cuts,a) for k,p in ps.items()}
                final[a]={k:solve(p,b0[k]) for k,p in problems[a].items()}
                # R2 does not inherit R1's final solve: both use identical R0 fallback.
                arms[a]={k:max(b0[k],value(r)) for k,r in final[a].items()};stage[a]=time.monotonic()-t
            rr=[*root.values()]+[v for cut in cuts for v in [cut['min_certificate'],cut['negative_max_certificate']]]+[v for a in final for v in final[a].values()]
            rec=dict(name=case['name'],epsilon=case['epsilon'],beta=float(m.layers[0].beta),target=target,selection=selection,root=root,cuts=cuts,final=final,
                     pair_bounds={a:{k:str(v) for k,v in vv.items()} for a,vv in arms.items()},lower={a:str(min(vv.values())) for a,vv in arms.items()},
                     method_seconds=dict(R0=setup_s+root_s,**{a:setup_s+root_s+aux_s+stage[a] for a in stage}),
                     stage_seconds=dict(setup=setup_s,root=root_s,auxiliary=aux_s,**stage),fallback_lp_calls=sum(r['status']!='solved' for r in rr),complete=all(r['status']=='solved' for r in rr),exact_global=None)
            # Persist the full attempted case even if the oracle hits the ceiling.
            trajectories=[];exact={k:None for k in ps};keys=set();oracle=MulticlassDyadicOracle(m);t=time.monotonic()
            for schedule in enumerate_legal_schedules(stream,case['epsilon'],max_schedules=c['max_schedules']):
                if budget():break
                dense=apply_schedule(stream,schedule,case['epsilon']);mem,spikes,counts,logits=trace(m,dense);other=oracle.simulate(dense,target)
                assert counts==other['counts'];pairs={k:logits[target]-logits[int(k)] for k in ps};assert min(pairs.values())==F(other['margin'])
                point=feasible_vector(ctx,base,schedule,mem,spikes)
                for p in [base,problems['R1'][next(iter(ps))],problems['R2'][next(iter(ps))]]:exact_feasible(p,point)
                for k in ps:
                    assert all(arms[a][k]<=pairs[k] for a in ARMS);exact[k]=pairs[k] if exact[k] is None else min(exact[k],pairs[k])
                keys.add(dense.astype(np.uint8).tobytes().hex());trajectories.append(dict(shifts=list(schedule.shifts),counts=counts,pair_margins={k:str(v) for k,v in pairs.items()}))
            # Exact coverage may finish just after the ceiling. Never start a new case afterwards.
            expected={s.shifts for s in enumerate_legal_schedules(stream,case['epsilon'],max_schedules=c['max_schedules'])}
            covered={tuple(v['shifts']) for v in trajectories}==expected
            if covered:
                assert keys==independent_rasters(stream,case['epsilon'])
                rec.update(exact_global=str(min(exact.values())),exact_pairs={k:str(v) for k,v in exact.items()})
            rec.update(oracle_complete=covered,oracle_seconds=time.monotonic()-t,schedule_count=len(trajectories),expected_schedules=len(expected),unique_rasters=len(keys))
            dump(dest/'trajectories.json',trajectories);dump(dest/'record.json',rec);records.append(rec);dump(out/'records.json',records)
            print(case['name'],'exact',rec['exact_global'],'bounds',[round(float(F(rec['lower'][a])),6) for a in ARMS],'fallbacks',rec['fallback_lp_calls'],flush=True)
            if not covered:break
    except Exception as e:
        interrupted=repr(e);dump(out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
    finally:
        dump(out/'records.json',records);dump(out/'summary.json',summarize(records,c))
        dump(out/'runtime.json',dict(seconds=time.monotonic()-start,lp_calls=calls,recorded_cases=len(records),expected_cases=32,budget_exhausted=budget(),failure=interrupted,training_performed=False))
    print('Producer finished. Separate arithmetic/trajectory audit required.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args().output)
