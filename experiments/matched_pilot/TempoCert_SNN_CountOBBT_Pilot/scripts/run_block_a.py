"""One bounded, all-case verifier study; no model optimization."""
import argparse,time,platform,traceback
from fractions import Fraction as F
from math import ceil,floor
from pathlib import Path
import numpy as np
from phase6b_common import ROOT,read,dump,check_manifest
from block_a_common import suite,setup,box,selection,branches,summarize,METHODS
from exact_prefix_cuts import solve_problem,prefix_problem,add_cuts,exact_feasible
from tiny_exact_cases import trace,feasible_vector,independent_rasters
from phase6b_oracles import MulticlassDyadicOracle
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule

def run(out):
    check_manifest();out=Path(out);out.mkdir(parents=True,exist_ok=True);c=read(ROOT/'configs/block_a.json');ss=suite(c);dump(out/'cases_before_outcomes.json',ss);dump(out/'configuration.json',c);dump(out/'source_manifest.json',read(ROOT/'SOURCE_SHA256.json'));dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__,torch_required=False));start=time.monotonic();calls=0;records=[]
    def solve(p,fallback):
        nonlocal calls
        if calls>=c['max_lp_calls'] or time.monotonic()-start>=c['total_seconds']:return dict(status='fallback',reason='predefined_global_budget',retained_lower=str(fallback),seconds=0.)
        calls+=1;begin=time.monotonic()
        try:
            result=solve_problem(p,min(c['lp_seconds'],max(.001,c['total_seconds']-(begin-start))));result.update(status='solved',seconds=time.monotonic()-begin);return result
        except Exception as e:return dict(status='fallback',reason=type(e).__name__+': '+str(e),retained_lower=str(fallback),seconds=time.monotonic()-begin)
    def value(r):return F(r['exact_dual_lower'] if r['status']=='solved' else r['retained_lower'])
    try:
        for case in ss:
            if time.monotonic()-start>=c['total_seconds']:break
            dest=out/'cases'/case['name'];dump(dest/'model.json',case['model']);begin=time.monotonic();m,stream,target,ctx,ps=setup(case,dest/'model.json',c);a0=box(m,target,ctx);sel=selection(ctx);setup_seconds=time.monotonic()-begin;dump(dest/'selection_before_lp.json',sel);base=next(iter(ps.values()));failures=0
            stage_begin=time.monotonic();root={k:solve(p,a0[k]) for k,p in ps.items()};failures+=sum(r['status']!='solved' for r in root.values());a1={k:max(a0[k],value(r)) for k,r in root.items()};root_stage=time.monotonic()-stage_begin;stage_begin=time.monotonic();cuts=[];aux_time=0.
            for prefix in sorted({(base['T']+1)//2,base['T']}):
                for j in range(base['H']):
                    low=int((ctx.lower[:prefix,j]>=ctx.theta).sum());high=int((ctx.upper[:prefix,j]>=ctx.theta).sum());l=solve(prefix_problem(base,j,prefix,1),F(low));u=solve(prefix_problem(base,j,prefix,-1),F(-high));failures+=int(l['status']!='solved')+int(u['status']!='solved');aux_time+=l['seconds']+u['seconds'];lo=max(low,ceil(value(l)));hi=min(high,floor(-value(u)));assert low<=lo<=hi<=high;cuts.append(dict(prefix=prefix,neuron=j,lower=lo,upper=hi,base_lower=low,base_upper=high,min_certificate=l,negative_max_certificate=u))
            qs={k:add_cuts(p,cuts) for k,p in ps.items()};cut_results={k:solve(p,a1[k]) for k,p in qs.items()};failures+=sum(r['status']!='solved' for r in cut_results.values());a2={k:max(a1[k],value(r)) for k,r in cut_results.items()};cut_stage=time.monotonic()-stage_begin;child_results={};arms={'A0':a0,'A1':a1,'A2':a2};arm_time={}
            for arm,kind in [('A3','event'),('A4','spike')]:
                stage_begin=time.monotonic();child_results[arm]={};arms[arm]={};arm_time[arm]=0.
                for k,p in qs.items():
                    children=branches(p,ctx,sel,kind);rr={n:solve(q,a2[k]) for n,q in children};failures+=sum(r['status']!='solved' for r in rr.values());arm_time[arm]+=sum(r['seconds'] for r in rr.values());child_results[arm][k]=rr;arms[arm][k]=max(a2[k],min(map(value,rr.values()))) if rr else a2[k]
                arm_time[arm]=time.monotonic()-stage_begin
            root_time=sum(r['seconds'] for r in root.values());cut_time=sum(r['seconds'] for r in cut_results.values());cost=dict(A0=setup_seconds,A1=setup_seconds+root_stage,A2=setup_seconds+root_stage+cut_stage);cost.update(A3=cost['A2']+arm_time['A3'],A4=cost['A2']+arm_time['A4'])
            # Exact outcomes are generated only after selection and all verifier solves.
            trajectories=[];exact={k:None for k in ps};keys=set();oracle=MulticlassDyadicOracle(m);oracle_start=time.monotonic()
            for schedule in enumerate_legal_schedules(stream,c['epsilon'],max_schedules=c['max_schedules']):
                if time.monotonic()-start>=c['total_seconds']:raise TimeoutError('Global producer budget during exact enumeration; no extension.')
                dense=apply_schedule(stream,schedule,c['epsilon']);mem,spikes,counts,logits=trace(m,dense);v=oracle.simulate(dense,target);assert counts==v['counts'];pairs={k:logits[target]-logits[int(k)] for k in ps};assert min(pairs.values())==F(v['margin']);point=feasible_vector(ctx,base,schedule,mem,spikes);exact_feasible(base,point);exact_feasible(next(iter(qs.values())),point)
                for arm,kind in [('A3','event'),('A4','spike')]:
                    children=dict(branches(next(iter(qs.values())),ctx,sel,kind))
                    if children:
                        match=str(stream.events[sel['event']].time+schedule.shifts[sel['event']]) if kind=='event' else str(spikes[sel['spike'][0]][sel['spike'][1]])
                        assert match in children;exact_feasible(children[match],point)
                for k in ps:
                    exact[k]=pairs[k] if exact[k] is None else min(exact[k],pairs[k]);assert all(arms[a][k]<=pairs[k] for a in METHODS)
                keys.add(dense.astype(np.uint8).tobytes().hex());trajectories.append(dict(shifts=list(schedule.shifts),counts=counts,pair_margins={k:str(v) for k,v in pairs.items()}))
            assert keys==independent_rasters(stream,c['epsilon']);truth=min(exact.values());record=dict(name=case['name'],cohort=case['cohort'],target=target,selection=sel,cuts=cuts,root=root,cut_results=cut_results,children=child_results,pair_bounds={a:{k:str(v) for k,v in values.items()} for a,values in arms.items()},lower={a:str(min(values.values())) for a,values in arms.items()},exact_pairs={k:str(v) for k,v in exact.items()},exact_global=str(truth),method_seconds=cost,stage_seconds=dict(setup=setup_seconds,root=root_stage,cut=cut_stage,event=arm_time['A3'],spike=arm_time['A4']),oracle_seconds=time.monotonic()-oracle_start,schedule_count=len(trajectories),unique_rasters=len(keys),fallback_lp_calls=failures,complete=failures==0)
            dump(dest/'trajectories.json',trajectories);dump(dest/'record.json',record);records.append(record);dump(out/'records.json',records);print(case['name'],'truth',round(float(truth),5),'bounds',[round(float(F(record['lower'][a])),5) for a in METHODS],'fallbacks',failures,flush=True)
        result=summarize(records,c);dump(out/'summary.json',result)
    except Exception as e:
        dump(out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));dump(out/'summary.json',dict(status='incomplete',decision='INCONCLUSIVE',block_b_gate_open=False));raise
    finally:dump(out/'runtime.json',dict(seconds=time.monotonic()-start,lp_calls=calls,expected_cases=88,recorded_cases=len(records),training_performed=False))
    print('Producer complete. Independent audit required.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args().output)
