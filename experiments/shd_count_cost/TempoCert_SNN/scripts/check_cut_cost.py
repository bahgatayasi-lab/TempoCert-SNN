"""Independent exact dual and count-box support audit with complete prior-panel replay."""
import argparse,time
from pathlib import Path
from fractions import Fraction as F
from math import ceil,floor
import numpy as np
from phase6b_common import ROOT,read,dump,check_manifest,sha
from cut_cost_common import context,schedules,summary
from phase6a_methods import load_model
from phase6b_oracles import MulticlassDyadicOracle
from independent_rational import corrected,rational_trace
from exact_prefix_cuts import prefix_problem,add_cuts,exact_feasible
from tiny_exact_cases import feasible_vector
from tempocert_snn.events import EventStream
from tempocert_snn.threat.retiming import apply_schedule

def input_checks(c):
    rows=read(ROOT/'inputs/fixed_panel.json');m=load_model(ROOT/'inputs/model.json');prov=read(ROOT/'inputs/provenance.json');assert sha(ROOT/'inputs/model.json')==prov['source_model_sha256'];assert len(rows)==c['expected_cases'] and [r['index'] for r in rows]==c['ids'] and [r['label'] for r in rows]==list(range(c['classes']));assert len(m.layers)==1 and m.layers[0].out_features==c['hidden'] and m.n_classes==c['classes'];oracle=MulticlassDyadicOracle(m);clean=0;attacks=0
    for row in rows:
        stream=EventStream.from_pairs(c['horizon'],c['lines'],row['events'])
        for name,q in schedules(row,stream,c):
            v=oracle.simulate(apply_schedule(stream,q,c['epsilon']),row['label']);previous=row['prior_nominal'] if name=='nominal' else row['prior_attack'];assert v['counts']==previous['counts'] and v['prediction']==previous['prediction'] and F(v['margin'])==F(previous['margin']);assert previous['index']==row['index'] and previous['label']==row['label']
            if name=='nominal':clean+=v['prediction']==row['label']
            else:assert v['prediction']!=row['label'] or F(v['margin'])<=0;attacks+=1
    assert clean==prov['known_prior_clean_correct'] and attacks==prov['known_prior_counterexamples'];assert clean-attacks==prov['known_robust_correct_upper_bound'];return dict(nominal_replays=len(rows),historical_counterexample_replays=attacks,nominal_correct=clean,robust_correct_upper_bound=clean-attacks)

def independent_box(m,label,lo,hi):
    result={}
    for k in range(m.n_classes):
        if k==label:continue
        positive=[];negative=[]
        for j in range(len(lo)):
            d=F(float(m.readout_weight[label,j]))-F(float(m.readout_weight[k,j]));(positive if d>=0 else negative).append((j,d))
        v=F(float(m.readout_bias[label]))-F(float(m.readout_bias[k]));v+=sum((d*int(lo[j]) for j,d in positive),F(0))+sum((d*int(hi[j]) for j,d in negative),F(0));result[str(k)]=str(v)
    return result

def audit(out):
    start=time.monotonic();check_manifest();c=read(ROOT/'configs/cut_cost.json');inputs=input_checks(c);rows=read(ROOT/'inputs/fixed_panel.json');out=Path(out);records=read(out/'records.json');assert len(records)<=c['expected_cases']
    for n,v in [('configuration',c),('frozen_panel',rows),('provenance',read(ROOT/'inputs/provenance.json')),('source_manifest',read(ROOT/'SOURCE_SHA256.json'))]:assert read(out/(n+'.json'))==v
    assert read(out/'unprocessed_ids.json')==[r['index'] for r in rows[len(records):]];duals=0;fallbacks=0;traces=0
    def verify(p,r,base):
        nonlocal duals,fallbacks
        assert np.isfinite(r['seconds']) and r['seconds']>=0
        if r['status']=='fallback':fallbacks+=1;assert F(r['retained_lower'])==base and isinstance(r['reason'],str);return base
        assert r['status']=='solved';duals+=1;value=corrected(p,r);assert all(np.isfinite(v) and v<=1e-6 for v in r['residuals'].values());return value
    for row,rec in zip(rows,records):
        assert rec['index']==row['index'] and rec['label']==row['label'];assert read(out/str(row['index'])/'record.json')==rec;m,stream,ctx,base,lo,hi,order=context(row,c);selected=order[:c['selected_neurons']];assert rec['selected_neurons']==selected;assert read(out/str(row['index'])/'selection_before_lp.json')==dict(neurons=selected,uncertainty=(hi-lo).tolist(),prefix=c['prefix']);assert rec['count_low']==lo.tolist() and rec['count_high']==hi.tolist();assert [(r['prefix'],r['neuron']) for r in rec['cuts']]==[(c['prefix'],j) for j in selected];cl=lo.copy();ch=hi.copy();fails=0
        for r in rec['cuts']:
            j=r['neuron'];low=int((ctx.lower[:c['prefix'],j]>=ctx.theta).sum());high=int((ctx.upper[:c['prefix'],j]>=ctx.theta).sum());v=verify(prefix_problem(base,j,c['prefix'],1),r['min_certificate'],F(low));w=verify(prefix_problem(base,j,c['prefix'],-1),r['negative_max_certificate'],F(-high));assert (r['base_lower'],r['base_upper'],r['lower'],r['upper'])==(low,high,max(low,ceil(v)),min(high,floor(-w)));cl[j]=r['lower'];ch[j]=r['upper'];fails+=sum(x['status']!='solved' for x in [r['min_certificate'],r['negative_max_certificate']])
        assert rec['tightened_count_low']==cl.tolist() and rec['tightened_count_high']==ch.tolist() and rec['lp_fallbacks']==fails;before=independent_box(m,row['label'],lo,hi);after=independent_box(m,row['label'],cl,ch);assert rec['baseline_bounds']==before and rec['tightened_bounds']==after;assert F(rec['baseline_global_lower'])==min(map(F,before.values())) and F(rec['tightened_global_lower'])==min(map(F,after.values()));assert all(F(after[k])>=F(before[k]) for k in before);q=add_cuts(base,rec['cuts']);oracle=MulticlassDyadicOracle(m)
        for name,schedule in schedules(row,stream,c):
            x=apply_schedule(stream,schedule,c['epsilon']);observed=oracle.simulate(x,row['label']);mem,spikes,counts,logits=rational_trace(m,x);assert counts==observed['counts'];pairs={str(k):str(logits[row['label']]-v) for k,v in enumerate(logits) if k!=row['label']};point=feasible_vector(ctx,base,schedule,mem,spikes);exact_feasible(base,point);exact_feasible(q,point);assert all(cl[j]<=v<=ch[j] for j,v in enumerate(counts));assert all(F(after[k])<=F(pairs[k]) for k in after);actual=dict(name=name,shifts=list(schedule.shifts),**observed,pair_margins=pairs);assert rec['nominal' if name=='nominal' else 'historical_attack']==actual;traces+=1
        assert (row['prior_attack'] is None)==(rec['historical_attack'] is None);assert np.isfinite(rec['baseline_seconds']) and np.isfinite(rec['tightened_seconds']) and 0<=rec['baseline_seconds']<=rec['tightened_seconds'];lp_time=sum(x['seconds'] for r in rec['cuts'] for x in [r['min_certificate'],r['negative_max_certificate']]);assert rec['tightened_seconds']-rec['baseline_seconds']>=lp_time-1e-9
    result=summary(records,c);assert read(out/'summary.json')==result;assert result['tightened_certified_correct']<=inputs['robust_correct_upper_bound'];runtime=read(out/'runtime.json');assert runtime['processed_examples']==len(records) and runtime['actual_auxiliary_lp_calls']<=c['max_lp_calls'] and runtime['rival_margin_lp_calls']==0 and runtime['parameters_updated'] is False
    checks=dict(status='passed',**inputs,processed_examples=len(records),corrected_auxiliary_duals=duals,fallbacks=fallbacks,full_rational_lp_trajectory_checks=traces,all_rival_readout_bound_sets=2*len(records),all_rival_margin_lp_solves=0,cut_violations=0,model_sha256=sha(ROOT/'inputs/model.json'),seconds=time.monotonic()-start,scope='Finite exact arithmetic/trajectory audit; not a universal proof, holdout or SHD training benefit.');dump(out/'independent_checks.json',checks);dump(out/'audited_decision.json',dict(audit='passed',study_status=result['status'],decision=result['decision'],block_b_gate_open=False,training_gate_open=False,publication_ready=False));print(checks,flush=True);print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);audit(p.parse_args().output)
