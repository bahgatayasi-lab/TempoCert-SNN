"""Independent exact coefficient/dual arithmetic and full covering-trajectory audit."""
import argparse,time
from fractions import Fraction as F
from math import ceil,floor
from pathlib import Path
import numpy as np
from phase6b_common import ROOT,read,dump,check_manifest
from block_a_common import suite,setup,selection,branches,summarize,METHODS
from independent_rational import corrected,rational_trace
from exact_prefix_cuts import prefix_problem,add_cuts,exact_feasible
from tiny_exact_cases import feasible_vector,independent_rasters
from phase6b_oracles import MulticlassDyadicOracle
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule,RetimingSchedule

def audit(output):
    start=time.monotonic();check_manifest();out=Path(output);c=read(ROOT/'configs/block_a.json');ss=suite(c);assert read(out/'cases_before_outcomes.json')==ss and read(out/'configuration.json')==c and read(out/'source_manifest.json')==read(ROOT/'SOURCE_SHA256.json');records=read(out/'records.json');assert len(records)<=88;counts=dict(corrected_duals=0,fallbacks=0,exact_schedules=0,event_child_coverage=0,spike_child_coverage=0)
    def verify(p,r,parent):
        assert np.isfinite(r['seconds']) and r['seconds']>=0
        if r['status']=='fallback':counts['fallbacks']+=1;assert F(r['retained_lower'])==parent and isinstance(r['reason'],str);return parent
        assert r['status']=='solved';counts['corrected_duals']+=1;v=corrected(p,r);assert all(np.isfinite(x) and x<=1e-6 for x in r['residuals'].values());return v
    for case,rec in zip(ss,records):
        assert rec['name']==case['name'] and rec['cohort']==case['cohort'];dest=out/'cases'/case['name'];assert read(dest/'model.json')==case['model'] and read(dest/'record.json')==rec;m,stream,target,ctx,ps=setup(case,dest/'model.json',c);sel=selection(ctx);assert rec['target']==target and rec['selection']==sel==read(dest/'selection_before_lp.json');base=next(iter(ps.values()));prefixes=sorted({(base['T']+1)//2,base['T']});assert [(r['prefix'],r['neuron']) for r in rec['cuts']]==[(t,j) for t in prefixes for j in range(base['H'])]
        # Independent exact count support, rather than the producer's box routine.
        lo=(ctx.lower>=ctx.theta).sum(0);hi=(ctx.upper>=ctx.theta).sum(0);a0={}
        for k in ps:
            v=F(float(m.readout_bias[target]))-F(float(m.readout_bias[int(k)]))
            for j in range(base['H']):d=F(float(m.readout_weight[target,j]))-F(float(m.readout_weight[int(k),j]));v+=d*int(lo[j] if d>=0 else hi[j])
            a0[k]=v
        a1={k:max(a0[k],verify(p,rec['root'][k],a0[k])) for k,p in ps.items()}
        for r in rec['cuts']:
            j=r['neuron'];t=r['prefix'];low=int((ctx.lower[:t,j]>=ctx.theta).sum());high=int((ctx.upper[:t,j]>=ctx.theta).sum());l=verify(prefix_problem(base,j,t,1),r['min_certificate'],F(low));u=verify(prefix_problem(base,j,t,-1),r['negative_max_certificate'],F(-high));assert (r['base_lower'],r['base_upper'],r['lower'],r['upper'])==(low,high,max(low,ceil(l)),min(high,floor(-u)))
        qs={k:add_cuts(p,rec['cuts']) for k,p in ps.items()};a2={k:max(a1[k],verify(p,rec['cut_results'][k],a1[k])) for k,p in qs.items()};arms=dict(A0=a0,A1=a1,A2=a2)
        for arm,kind in [('A3','event'),('A4','spike')]:
            arms[arm]={}
            for k,p in qs.items():
                children=dict(branches(p,ctx,sel,kind));assert set(children)==set(rec['children'][arm][k]);v=[verify(q,rec['children'][arm][k][n],a2[k]) for n,q in children.items()];arms[arm][k]=max(a2[k],min(v)) if v else a2[k]
        assert rec['pair_bounds']=={a:{k:str(v) for k,v in vv.items()} for a,vv in arms.items()} and rec['lower']=={a:str(min(vv.values())) for a,vv in arms.items()}
        trajectories=read(dest/'trajectories.json');expected={q.shifts for q in enumerate_legal_schedules(stream,c['epsilon'],max_schedules=c['max_schedules'])};seen=set();rasters=set();exact={k:None for k in ps};oracle=MulticlassDyadicOracle(m)
        for r in trajectories:
            schedule=RetimingSchedule(tuple(r['shifts']));assert schedule.shifts in expected and schedule.shifts not in seen;seen.add(schedule.shifts);dense=apply_schedule(stream,schedule,c['epsilon']);mem,spikes,counts_,logits=rational_trace(m,dense);v=oracle.simulate(dense,target);assert counts_==r['counts']==v['counts'];pairs={k:logits[target]-logits[int(k)] for k in ps};assert r['pair_margins']=={k:str(v) for k,v in pairs.items()} and min(pairs.values())==F(v['margin']);point=feasible_vector(ctx,base,schedule,mem,spikes);exact_feasible(base,point);exact_feasible(next(iter(qs.values())),point)
            for arm,kind in [('A3','event'),('A4','spike')]:
                children=dict(branches(next(iter(qs.values())),ctx,sel,kind))
                if children:
                    matching=str(stream.events[sel['event']].time+schedule.shifts[sel['event']]) if kind=='event' else str(spikes[sel['spike'][0]][sel['spike'][1]]);assert matching in children;exact_feasible(children[matching],point);counts[kind+'_child_coverage']+=1
            for k in ps:
                assert all(arms[a][k]<=pairs[k] for a in METHODS);exact[k]=pairs[k] if exact[k] is None else min(exact[k],pairs[k])
            rasters.add(dense.astype(np.uint8).tobytes().hex());counts['exact_schedules']+=1
        assert seen==expected and rasters==independent_rasters(stream,c['epsilon']);assert rec['schedule_count']==len(seen) and rec['unique_rasters']==len(rasters) and rec['exact_pairs']=={k:str(v) for k,v in exact.items()} and F(rec['exact_global'])==min(exact.values())
        results=[*rec['root'].values(),*rec['cut_results'].values()]+[v for r in rec['cuts'] for v in [r['min_certificate'],r['negative_max_certificate']]]+[v for arm in ['A3','A4'] for rr in rec['children'][arm].values() for v in rr.values()];fails=sum(r['status']!='solved' for r in results);assert rec['fallback_lp_calls']==fails and rec['complete']==(fails==0)
        cost=rec['method_seconds'];assert all(np.isfinite(v) and v>=0 for v in cost.values());assert cost['A0']<=cost['A1']<=cost['A2']<=cost['A3'] and cost['A2']<=cost['A4']
        root_time=sum(r['seconds'] for r in rec['root'].values());aux_time=sum(r['min_certificate']['seconds']+r['negative_max_certificate']['seconds'] for r in rec['cuts']);cut_time=sum(r['seconds'] for r in rec['cut_results'].values());stage=rec['stage_seconds'];assert all(np.isfinite(v) and v>=0 for v in stage.values());assert stage['root']>=root_time-1e-9 and stage['cut']>=aux_time+cut_time-1e-9;assert np.isclose(cost['A0'],stage['setup']) and np.isclose(cost['A1'],cost['A0']+stage['root']) and np.isclose(cost['A2'],cost['A1']+stage['cut'])
        for arm,kind in [('A3','event'),('A4','spike')]:
            assert stage[kind]>=sum(v['seconds'] for rr in rec['children'][arm].values() for v in rr.values())-1e-9;assert np.isclose(cost[arm],cost['A2']+stage[kind])
    result=summarize(records,c);assert read(out/'summary.json')==result;runtime=read(out/'runtime.json');assert runtime['recorded_cases']==len(records) and runtime['lp_calls']<=c['max_lp_calls']
    check=dict(status='passed',**counts,recorded_cases=len(records),expected_cases=88,false_positive_bounds=0,missing_recorded_trajectories=0,seconds=time.monotonic()-start,scope='Finite suite implementation audit, not a universal proof or dataset-scale benefit.');dump(out/'independent_checks.json',check)
    eligible=result['status']=='complete' and result['selected_arm'] is not None;decision=dict(audit='passed',block_b_gate_open=eligible,selected_arm=result['selected_arm'] if eligible else None,decision='PLAN_BLOCK_B' if eligible else 'STOP_BRANCHING_VARIANT_NO_BLOCK_B',publication_ready=False,training_performed=False);dump(out/'audited_decision.json',decision);print(check,flush=True);print(decision,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);audit(p.parse_args().output)
