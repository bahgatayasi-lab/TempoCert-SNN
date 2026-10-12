"""Separate arithmetic and coverage checker; not independent peer review."""
import argparse,time
from pathlib import Path
from fractions import Fraction as F
from math import ceil,floor
import numpy as np
from phase6b_common import ROOT,read,dump,check_manifest
from count_obbt_common import suite,setup,box,with_cuts,summarize,ARMS
from independent_rational import corrected,rational_trace
from check_frozen_controls import run_controls
from exact_prefix_cuts import prefix_problem,exact_feasible
from tiny_exact_cases import feasible_vector,independent_rasters
from phase6b_oracles import MulticlassDyadicOracle
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule,RetimingSchedule

def audit(output):
    start=time.monotonic();check_manifest();out=Path(output);c=read(ROOT/'configs/count_obbt.json');ss=suite(c)
    assert read(out/'configuration.json')==c and read(out/'cases_before_outcomes.json')==ss
    assert read(out/'source_manifest.json')==read(ROOT/'SOURCE_SHA256.json')
    records=read(out/'records.json');assert len(records)<=32
    counts=dict(corrected_duals=0,fallbacks=0,attempted_lp_calls=0,exact_schedules=0)
    def verify(p,r,fallback):
        assert np.isfinite(r['seconds']) and r['seconds']>=0
        counts['attempted_lp_calls']+=int(r['attempted'])
        if r['status']=='fallback':
            counts['fallbacks']+=1;assert F(r['retained_lower'])==fallback and isinstance(r['reason'],str);return fallback
        assert r['status']=='solved' and r['attempted'];counts['corrected_duals']+=1
        assert all(np.isfinite(v) and v<=1e-6 for v in r['residuals'].values())
        return corrected(p,r)
    for case,rec in zip(ss,records):
        assert rec['name']==case['name'] and rec['epsilon']==case['epsilon'] and rec['beta']==case['model']['layers'][0]['beta'];dest=out/'cases'/case['name']
        assert read(dest/'model.json')==case['model'] and read(dest/'record.json')==rec
        m,stream,target,ctx,ps=setup(case,dest/'model.json',c);assert target==rec['target'];base=next(iter(ps.values()))
        selection=[dict(prefix=p,neuron=j) for p in sorted({(base['T']+1)//2,base['T']}) for j in range(base['H'])]
        assert selection==rec['selection']==read(dest/'selection_before_lp.json')
        fallback=box(m,target,ctx);b0={k:max(fallback[k],verify(p,rec['root'][k],fallback[k])) for k,p in ps.items()}
        assert [(r['prefix'],r['neuron']) for r in rec['cuts']]==[(s['prefix'],s['neuron']) for s in selection]
        for r in rec['cuts']:
            p=r['prefix'];j=r['neuron'];low=int((ctx.lower[:p,j]>=ctx.theta).sum());high=int((ctx.upper[:p,j]>=ctx.theta).sum())
            l=verify(prefix_problem(base,j,p,1),r['min_certificate'],F(low));u=verify(prefix_problem(base,j,p,-1),r['negative_max_certificate'],F(-high))
            lower=max(F(low),l);upper=min(F(high),-u)
            assert (r['base_lower'],r['base_upper'])==(low,high)
            assert F(r['continuous_lower'])==lower and F(r['continuous_upper'])==upper and lower<=upper
            assert (r['integer_lower'],r['integer_upper'])==(ceil(lower),floor(upper))
            # Independently check the exact RHS inequalities and minimal outward rounding.
            for stored,truth in [(r['upper_rhs'],upper),(r['negative_lower_rhs'],-lower)]:
                assert np.isfinite(stored) and F(stored)>=truth
                assert F(float(np.nextafter(stored,-np.inf)))<truth
        problems={a:{k:with_cuts(p,rec['cuts'],a) for k,p in ps.items()} for a in ['R1','R2']}
        arms={'R0':b0}
        for a in ['R1','R2']:
            arms[a]={k:max(b0[k],verify(p,rec['final'][a][k],b0[k])) for k,p in problems[a].items()}
        assert rec['pair_bounds']=={a:{k:str(v) for k,v in vv.items()} for a,vv in arms.items()}
        assert rec['lower']=={a:str(min(vv.values())) for a,vv in arms.items()}
        trajectories=read(dest/'trajectories.json');expected={s.shifts for s in enumerate_legal_schedules(stream,case['epsilon'],max_schedules=c['max_schedules'])};seen=set();keys=set();exact={k:None for k in ps};oracle=MulticlassDyadicOracle(m)
        for r in trajectories:
            schedule=RetimingSchedule(tuple(r['shifts']));assert schedule.shifts in expected and schedule.shifts not in seen;seen.add(schedule.shifts)
            dense=apply_schedule(stream,schedule,case['epsilon']);mem,spikes,cs,logits=rational_trace(m,dense);v=oracle.simulate(dense,target)
            assert cs==r['counts']==v['counts'];pairs={k:logits[target]-logits[int(k)] for k in ps}
            assert r['pair_margins']=={k:str(v) for k,v in pairs.items()} and min(pairs.values())==F(v['margin'])
            point=feasible_vector(ctx,base,schedule,mem,spikes)
            for p in [base,problems['R1'][next(iter(ps))],problems['R2'][next(iter(ps))]]:exact_feasible(p,point)
            for k in ps:
                assert all(arms[a][k]<=pairs[k] for a in ARMS)
                exact[k]=pairs[k] if exact[k] is None else min(exact[k],pairs[k])
            keys.add(dense.astype(np.uint8).tobytes().hex());counts['exact_schedules']+=1
        assert rec['oracle_complete']==(seen==expected)
        assert rec['schedule_count']==len(seen) and rec['expected_schedules']==len(expected) and rec['unique_rasters']==len(keys)
        if rec['oracle_complete']:
            assert keys==independent_rasters(stream,case['epsilon'])
            assert rec['exact_pairs']=={k:str(v) for k,v in exact.items()} and F(rec['exact_global'])==min(exact.values())
        else:assert rec['exact_global'] is None
        rr=[*rec['root'].values()]+[v for cut in rec['cuts'] for v in [cut['min_certificate'],cut['negative_max_certificate']]]+[v for a in rec['final'] for v in rec['final'][a].values()]
        assert rec['complete']==all(v['status']=='solved' for v in rr) and rec['fallback_lp_calls']==sum(v['status']!='solved' for v in rr)
        stage=rec['stage_seconds'];assert all(np.isfinite(v) and v>=0 for v in stage.values())
        assert stage['root']+1e-9>=sum(v['seconds'] for v in rec['root'].values())
        assert stage['auxiliary']+1e-9>=sum(cut[q]['seconds'] for cut in rec['cuts'] for q in ['min_certificate','negative_max_certificate'])
        assert np.isclose(rec['method_seconds']['R0'],stage['setup']+stage['root'])
        for a in ['R1','R2']:
            assert stage[a]+1e-9>=sum(v['seconds'] for v in rec['final'][a].values())
            assert np.isclose(rec['method_seconds'][a],stage['setup']+stage['root']+stage['auxiliary']+stage[a])
    summary=summarize(records,c);assert read(out/'summary.json')==summary
    runtime=read(out/'runtime.json');assert runtime['recorded_cases']==len(records) and runtime['lp_calls']==counts['attempted_lp_calls']<=704 and runtime['failure'] is None
    controls=run_controls(out)
    eligible=summary['decision']=='PROVISIONAL_UTILITY_SCREEN_PASS_PENDING_AUDIT' and controls['status']=='passed'
    result=dict(status='passed',**counts,recorded_cases=len(records),expected_cases=32,controls_status=controls['status'],full_oracle_coverage=summary['exact_completed']==32,invalid_bounds=0,seconds=time.monotonic()-start,
                scope='Separate exact arithmetic and finite-trajectory implementation check written by the same assistant; not independent mathematical review.')
    dump(out/'audit.json',result);dump(out/'audited_decision.json',dict(audit='passed',decision='INTERNAL_UTILITY_SCREEN_PASS' if eligible else (summary['decision'] if controls['status']=='passed' else 'INCONCLUSIVE_CONTROLS_INCOMPLETE'),publication_ready=False,independent_replication=False))
    print(result,flush=True);print(read(out/'audited_decision.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);audit(p.parse_args().output)
