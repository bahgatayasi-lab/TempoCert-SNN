"""Six fixed validity controls, no LP calls and a separate 60-second budget."""
import time
from fractions import Fraction as F
import numpy as np
from phase6b_common import ROOT,read,dump
from phase6a_methods import load_model
from tiny_exact_cases import stream_of_case,trace,feasible_vector,independent_rasters
from independent_rational import rational_trace
from phase6b_oracles import MulticlassDyadicOracle
from multiclass_lp import make_context,assemble
from exact_prefix_cuts import exact_feasible
from tempocert_snn.threat.retiming import enumerate_legal_schedules,apply_schedule

def run_controls(out):
    start=time.monotonic();records=[]
    for case in read(ROOT/'frozen_inputs/frozen_controls.json'):
        if time.monotonic()-start>=60:break
        dest=out/'controls'/case['name'];dump(dest/'model.json',case['model']);m=load_model(dest/'model.json')
        if case['name']=='non_dyadic_objective_rejection':
            mismatches=[]
            for a in range(m.n_classes):
                for b in range(m.n_classes):
                    if a==b:continue
                    for j in range(m.layers[0].out_features):
                        exact=F(float(m.readout_weight[a,j]))-F(float(m.readout_weight[b,j]))
                        stored=F(float(m.readout_weight[a,j]-m.readout_weight[b,j]))
                        if exact!=stored:mismatches.append(dict(target=a,rival=b,neuron=j,delta=str(exact-stored)))
            assert mismatches and any(r['target']==0 and r['rival']==1 and r['neuron']==0 for r in mismatches)
            records.append(dict(name=case['name'],status='passed',action='rejected_before_solves',mismatches=mismatches,lp_calls=0))
            continue
        stream=stream_of_case(case);ctx=make_context(m,stream,case['epsilon'],0.);p=assemble(m,ctx,0,1)
        expected={s.shifts for s in enumerate_legal_schedules(stream,case['epsilon'],max_schedules=10000)}
        seen=set();keys=set();trajectories=[];equalities=0;oracle=MulticlassDyadicOracle(m)
        for schedule in enumerate_legal_schedules(stream,case['epsilon'],max_schedules=10000):
            if time.monotonic()-start>=60:break
            x=apply_schedule(stream,schedule,case['epsilon']);u,s,counts,logits=rational_trace(m,x)
            assert (u,s,counts,logits)==trace(m,x)
            v=oracle.simulate(x,0);assert counts==v['counts'] and min(logits[0]-logits[k] for k in [1,2])==F(v['margin'])
            exact_feasible(p,feasible_vector(ctx,p,schedule,u,s));seen.add(schedule.shifts);keys.add(x.astype(np.uint8).tobytes().hex())
            equalities+=sum(q==F(float(m.layers[0].theta)) for row in u for q in row)
            trajectories.append(dict(shifts=list(schedule.shifts),counts=counts,membranes=[[str(v) for v in row] for row in u],spikes=s))
        covered=seen==expected
        if covered:assert keys==independent_rasters(stream,case['epsilon'])
        if case['name']=='inclusive_threshold' and covered:assert equalities>0
        dump(dest/'trajectories.json',trajectories)
        records.append(dict(name=case['name'],status='passed' if covered else 'incomplete',schedules=len(seen),expected_schedules=len(expected),threshold_equalities=equalities,lp_calls=0))
        if not covered:break
    result=dict(status='passed' if len(records)==6 and all(r['status']=='passed' for r in records) else 'incomplete',expected_controls=6,recorded_controls=len(records),records=records,seconds=time.monotonic()-start,lp_calls=0,scope='Same-assistant finite validity controls, not independent review.')
    dump(out/'controls_checks.json',result);return result
