import argparse,time,platform,traceback
from pathlib import Path
from fractions import Fraction as F
from math import ceil,floor
import numpy as np
from phase6b_common import ROOT,read,dump,check_manifest,sha
from cut_cost_common import context,support,schedules,summary
from exact_prefix_cuts import prefix_problem,solve_problem,add_cuts,exact_feasible
from independent_rational import rational_trace
from tiny_exact_cases import feasible_vector
from phase6b_oracles import MulticlassDyadicOracle
from tempocert_snn.threat.retiming import apply_schedule

def run(out):
    check_manifest();c=read(ROOT/'configs/cut_cost.json');rows=read(ROOT/'inputs/fixed_panel.json');assert len(rows)==c['expected_cases'] and [r['index'] for r in rows]==c['ids'] and [r['label'] for r in rows]==list(range(c['classes']));out=Path(out);out.mkdir(parents=True,exist_ok=True);records=[];calls=0;start=time.monotonic();model_hash=sha(ROOT/'inputs/model.json')
    for n,v in [('configuration',c),('frozen_panel',rows),('provenance',read(ROOT/'inputs/provenance.json')),('source_manifest',read(ROOT/'SOURCE_SHA256.json'))]:dump(out/(n+'.json'),v)
    dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=__import__('scipy').__version__,torch_required=False,device='cpu'))
    def solve(p,fallback):
        nonlocal calls
        remaining=c['total_seconds']-(time.monotonic()-start)
        if remaining<=0 or calls>=c['max_lp_calls']:return dict(status='fallback',reason='predefined_global_budget',retained_lower=str(fallback),seconds=0.)
        calls+=1;begin=time.monotonic()
        try:
            r=solve_problem(p,min(c['lp_seconds'],remaining));r.update(status='solved',seconds=time.monotonic()-begin);return r
        except Exception as e:return dict(status='fallback',reason=type(e).__name__+': '+str(e),retained_lower=str(fallback),seconds=time.monotonic()-begin)
    def value(r):return F(r['exact_dual_lower'] if r['status']=='solved' else r['retained_lower'])
    try:
        for row in rows:
            if time.monotonic()-start>=c['total_seconds']:break
            begin=time.monotonic();m,stream,ctx,base,lo,hi,order=context(row,c);selected=order[:c['selected_neurons']];before=support(m,row['label'],lo,hi);baseline_seconds=time.monotonic()-begin;dump(out/str(row['index'])/'selection_before_lp.json',dict(neurons=selected,uncertainty=(hi-lo).tolist(),prefix=c['prefix']));cut_begin=time.monotonic();cuts=[];cl=lo.copy();ch=hi.copy()
            for j in selected:
                low=int((ctx.lower[:c['prefix'],j]>=ctx.theta).sum());high=int((ctx.upper[:c['prefix'],j]>=ctx.theta).sum());a=solve(prefix_problem(base,j,c['prefix'],1),F(low));b=solve(prefix_problem(base,j,c['prefix'],-1),F(-high));lower=max(low,ceil(value(a)));upper=min(high,floor(-value(b)));assert low<=lower<=upper<=high;cl[j]=lower;ch[j]=upper;cuts.append(dict(neuron=j,prefix=c['prefix'],base_lower=low,base_upper=high,lower=lower,upper=upper,min_certificate=a,negative_max_certificate=b))
            after=support(m,row['label'],cl,ch);tightened_seconds=baseline_seconds+time.monotonic()-cut_begin;assert all(F(after[k])>=F(before[k]) for k in before);q=add_cuts(base,cuts);oracle=MulticlassDyadicOracle(m);witnesses=[];audit_begin=time.monotonic()
            for name,schedule in schedules(row,stream,c):
                x=apply_schedule(stream,schedule,c['epsilon']);observed=oracle.simulate(x,row['label']);mem,spikes,counts,logits=rational_trace(m,x);assert counts==observed['counts'];pairs={str(k):str(logits[row['label']]-v) for k,v in enumerate(logits) if k!=row['label']};assert min(map(F,pairs.values()))==F(observed['margin']);point=feasible_vector(ctx,base,schedule,mem,spikes);exact_feasible(base,point);exact_feasible(q,point);assert all(cl[j]<=v<=ch[j] for j,v in enumerate(counts));assert all(F(after[k])<=F(pairs[k]) for k in after)
                if name=='nominal':assert observed['counts']==row['prior_nominal']['counts'] and observed['prediction']==row['prior_nominal']['prediction'] and F(observed['margin'])==F(row['prior_nominal']['margin'])
                else:
                    assert observed['prediction']!=row['label'] or F(observed['margin'])<=0
                    old=row['prior_attack'];assert F(observed['margin'])==F(old['margin'])
                witnesses.append(dict(name=name,shifts=list(schedule.shifts),**observed,pair_margins=pairs))
            fallback=sum(v['status']!='solved' for r in cuts for v in [r['min_certificate'],r['negative_max_certificate']]);rec=dict(index=row['index'],label=row['label'],selected_neurons=selected,count_low=lo.tolist(),count_high=hi.tolist(),tightened_count_low=cl.tolist(),tightened_count_high=ch.tolist(),cuts=cuts,baseline_bounds=before,tightened_bounds=after,baseline_global_lower=str(min(map(F,before.values()))),tightened_global_lower=str(min(map(F,after.values()))),nominal=next(w for w in witnesses if w['name']=='nominal'),historical_attack=next((w for w in witnesses if w['name']=='historical_attack'),None),baseline_seconds=baseline_seconds,tightened_seconds=tightened_seconds,witness_check_seconds=time.monotonic()-audit_begin,lp_fallbacks=fallback);records.append(rec);dump(out/'records.json',records);dump(out/str(row['index'])/'record.json',rec);assert sha(ROOT/'inputs/model.json')==model_hash;print('ID',row['index'],'label',row['label'],'count-box',round(float(F(rec['baseline_global_lower'])),3),'->',round(float(F(rec['tightened_global_lower'])),3),'fallbacks',fallback,flush=True)
        dump(out/'summary.json',summary(records,c));dump(out/'unprocessed_ids.json',[r['index'] for r in rows[len(records):]])
    except Exception as e:dump(out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));dump(out/'summary.json',dict(status='incomplete',decision='INCONCLUSIVE',block_b_gate_open=False));raise
    finally:dump(out/'runtime.json',dict(seconds=time.monotonic()-start,actual_auxiliary_lp_calls=calls,maximum_auxiliary_lp_calls=c['max_lp_calls'],processed_examples=len(records),expected_examples=c['expected_cases'],rival_margin_lp_calls=0,parameters_updated=False))
    print('Producer complete; independent audit required.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args().output)
