"""Fixed count-box comparison and full-panel denominators."""
from fractions import Fraction as F
import numpy as np
from phase6b_common import ROOT,read
from phase6a_methods import load_model
from multiclass_lp import make_context,assemble
from tempocert_snn.events import EventStream
from tempocert_snn.threat.retiming import RetimingSchedule,apply_schedule,is_legal_schedule
from phase6b_oracles import MulticlassDyadicOracle

def support(m,target,lo,hi):
    out={}
    for k in range(m.n_classes):
        if k==target:continue
        value=F(float(m.readout_bias[target]))-F(float(m.readout_bias[k]))
        for j in range(len(lo)):
            d=F(float(m.readout_weight[target,j]))-F(float(m.readout_weight[k,j]));value+=d*int(lo[j] if d>=0 else hi[j])
        out[str(k)]=str(value)
    return out

def context(row,c):
    m=load_model(ROOT/'inputs/model.json');stream=EventStream.from_pairs(c['horizon'],c['lines'],row['events']);ctx=make_context(m,stream,c['epsilon'],0.);other=next(k for k in range(m.n_classes) if k!=row['label']);base=assemble(m,ctx,row['label'],other);lo=(ctx.lower>=ctx.theta).sum(0).astype(int);hi=(ctx.upper>=ctx.theta).sum(0).astype(int);order=sorted(range(len(lo)),key=lambda j:(-int(hi[j]-lo[j]),j));return m,stream,ctx,base,lo,hi,order

def schedules(row,stream,c):
    out=[('nominal',RetimingSchedule((0,)*len(stream.events)))]
    if row['prior_attack'] is not None:out.append(('historical_attack',RetimingSchedule(tuple(row['prior_attack']['shifts']))))
    for _,q in out:assert is_legal_schedule(stream,q,c['epsilon'])
    return out

def summary(records,c):
    processed=len(records);good=sum(r['lp_fallbacks']==0 for r in records);bas=sum(F(r['baseline_global_lower'])>0 and r['nominal']['prediction']==r['label'] for r in records);tight=sum(F(r['tightened_global_lower'])>0 and r['nominal']['prediction']==r['label'] for r in records);gains=[float(F(r['tightened_global_lower'])-F(r['baseline_global_lower'])) for r in records]
    return dict(status='complete' if processed==c['expected_cases'] else 'incomplete',expected_examples=c['expected_cases'],processed_examples=processed,unprocessed_examples=c['expected_cases']-processed,nominal_correct_processed=sum(r['nominal']['prediction']==r['label'] for r in records),baseline_certified_correct=bas,tightened_certified_correct=tight,certificate_denominator=c['expected_cases'],all_auxiliary_solves_successful_examples=good,lp_fallbacks=sum(r['lp_fallbacks'] for r in records),positive_bound_gain_examples=sum(v>1e-6 for v in gains),mean_global_bound_gain_processed=float(np.mean(gains)) if gains else None,total_selected_count_width_reduction=sum(sum(r['count_high'])-sum(r['count_low'])-(sum(r['tightened_count_high'])-sum(r['tightened_count_low'])) for r in records),mean_baseline_seconds_processed=float(np.mean([r['baseline_seconds'] for r in records])) if records else None,mean_tightened_seconds_processed=float(np.mean([r['tightened_seconds'] for r in records])) if records else None,known_historical_witnesses_processed=sum(r['historical_attack'] is not None for r in records),known_panel_robust_correct_upper_bound=read(ROOT/'inputs/provenance.json')['known_robust_correct_upper_bound'],all_rivals_aggregated=True,rival_margin_lp_solves=0,training_performed=False,branching_performed=False,block_b_gate_open=False,decision='DESCRIPTIVE_COST_STUDY_ONLY_KEEP_TRAINING_AND_BRANCHING_GATES_CLOSED',interpretation='S0/S1 exact support over count boxes; auxiliary count LPs only. Not the coupled LP A2 method, not holdout or task superiority. Negative-bound gains are not positive certificates or exact relaxation gaps. Unprocessed cases are abstentions in the fixed full-panel denominator.')
