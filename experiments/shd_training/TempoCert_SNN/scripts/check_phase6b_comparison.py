"""Finite result, exposure, exact-replay and denominator audit."""
import argparse
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
from phase6b_common import ROOT,read,dump,sha,ranked,stream_of,check_manifest
from phase6a_methods import load_model,exact_box_margin,model_dict
from phase6b_oracles import MulticlassDyadicOracle
from evaluate_phase6b_comparison import summarize
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.training.harness import numpy_snapshot
from tempocert_snn.verification.rational import rational_simulate
from tempocert_snn.threat.retiming import RetimingSchedule,apply_schedule,is_legal_schedule

def check(output):
    check_manifest()
    out=Path(output);c=read(out/'configuration.json');assert c==read(ROOT/'configs/phase6b_training.json')
    base=read(ROOT/'configs/phase6b.json');prior=ROOT/'inputs/prior6b';split=read(prior/'split_frozen.json');panel=read(prior/'panel.json');val=np.load(prior/'validation.npz')
    train_ids=split['indices']['train'];train_set=set(train_ids);assert not train_set&set(split['indices']['validation'])
    selection=read(out/'certificate_selection.json');classes=sorted(set(split['labels']))
    rankings={y:ranked([i for i in train_ids if split['labels'][i]==y],c['certificate_selection_seed'],y) for y in classes}
    expected_selection=[rankings[y][cycle%len(rankings[y])] for cycle in range((len(selection)+len(classes)-1)//len(classes)) for y in classes][:len(selection)]
    assert selection==expected_selection and set(selection)<=train_set
    protocol=read(out/'training_protocol.json')
    assert protocol['configuration_sha256']==sha(ROOT/'configs/phase6b_training.json')
    assert protocol['source_manifest_sha256']==sha(ROOT/'SOURCE_SHA256.json')
    assert protocol['initial_model_sha256']==sha(prior/'models/snn.json')
    assert protocol['split_sha256']==sha(prior/'split_frozen.json')
    gen=torch.Generator().manual_seed(c['shuffle_seed']);expected=[]
    for epoch in range(1,c['epochs']+1):
        order=[train_ids[j] for j in torch.randperm(len(train_ids),generator=gen).tolist()]
        expected.extend([(epoch,order[a:a+c['batch_size']]) for a in range(0,len(order),c['batch_size'])])
    summary=read(out/'summary.json');arms={};validation_queries=0;attack_replays=0;fraction_checks=0;nominal_fraction_checks=0;complete_calls=0
    for name in c['arms']:
        dest=out/name
        if not (dest/'status.json').exists():arms[name]=dict(training_complete=False,status='training_missing');continue
        status=read(dest/'status.json');updates=read(dest/'updates.json')
        assert sha(dest/'initial_model.json')==sha(prior/'models/snn.json')
        assert status['final_model_sha256']==sha(dest/'model.json')
        assert [(u['epoch'],u['indices']) for u in updates]==expected[:len(updates)]
        assert status['updates']==len(updates) and status['clean_examples_seen']==sum(len(u['indices']) for u in updates)
        lp_updates=[u for u in updates if 'certificate_index' in u]
        assert status['lp_updates']==len(lp_updates)
        for j,u in enumerate(lp_updates):
            assert name=='certificate_aware' and u['step']%c['certificate_every_updates']==0 and u['certificate_index']==selection[j]
            assert u['lp']['label']==split['labels'][u['certificate_index']] and u['lp']['competitor']!=u['lp']['label']
            assert 0<=u['lp']['competitor']<len(classes)
            for key in ['max_equality_residual','max_inequality_violation','max_bound_violation','max_stationarity_residual']:assert u['lp'][key]<=1e-6
            assert abs(u['lp']['primal_dual_gap'])<=1e-5
        if name=='certificate_aware' and (dest/'calibration.json').exists():
            cal=read(dest/'calibration.json');assert cal['indices']==selection[:20] and cal['lp_index']==selection[0]
            scale=min(c['certificate_scale_max'],c['certificate_gradient_ratio']*cal['ce_gradient_norm']/cal['lp_gradient_norm'])
            assert scale==cal['fixed_scale'] and all(u['fixed_scale']==scale for u in lp_updates)
        if name=='timing_adversarial':
            for u in updates:assert u['attack_indices']==u['indices'][:c['attack_batch_size']] and u['attack_examples']==len(u['attack_indices'])
        if not status['complete']:
            arms[name]=dict(training_complete=False,status='training_incomplete',reason=status['reason'],training_seconds=status['seconds']);continue
        assert len(updates)==len(expected)
        if name=='certificate_aware':assert len(lp_updates)==sum(j%c['certificate_every_updates']==0 for j in range(len(expected)))
        m=load_model(dest/'model.json');oracle=MulticlassDyadicOracle(m)
        tm=TorchSoftResetLIFClassifier.from_numpy(m,dtype=torch.float32,device='cpu')
        tm.load_state_dict(torch.load(dest/'last_checkpoint.pt',map_location='cpu',weights_only=True));assert model_dict(numpy_snapshot(tm))==read(dest/'model.json')
        nominal=read(dest/'nominal_exact.json')
        expected_nominal=[dict(index=int(i),label=int(y),**oracle.simulate(x,int(y))) for x,y,i in zip(val['x'],val['labels'],val['indices'])]
        assert nominal==expected_nominal;validation_queries+=len(nominal)
        for j in sorted(set([0,len(panel)-1])):
            row=panel[j];x=stream_of(row,base).to_dense();counts,margin=rational_simulate(m,x,row['label']);exact=oracle.simulate(x,row['label'])
            assert counts==exact['counts'] and margin==F(exact['margin']);nominal_fraction_checks+=1
        attack=read(dest/'adaptive_attack.json');witnesses={};seen=set()
        clean=[j for j,r in enumerate(panel) if oracle.simulate(stream_of(r,base).to_dense(),r['label'])['prediction']==r['label']]
        for rec in attack['records']:
            j=rec['row'];row=panel[j];assert j in clean and rec['index']==row['index'] and rec['label']==row['label']
            key=(rec['restart'],rec['step'],j);assert key not in seen;seen.add(key)
            assert 0<=rec['restart']<c['evaluation_attack_restarts'] and 0<=rec['step']<=c['evaluation_attack_steps']
            s=stream_of(row,base);q=RetimingSchedule(tuple(rec['shifts']));assert is_legal_schedule(s,q,1)
            result=oracle.simulate(apply_schedule(s,q,1),row['label']);assert all(rec[k]==result[k] for k in result);attack_replays+=1
            if result['prediction']!=row['label'] and (str(j) not in witnesses or F(result['margin'])<F(witnesses[str(j)]['margin'])):witnesses[str(j)]=rec
        if attack['completed']:assert seen=={(r,s,j) for r in range(c['evaluation_attack_restarts']) for s in range(c['evaluation_attack_steps']+1) for j in clean}
        assert attack['witnesses']==witnesses and attack['counterexamples']==len(witnesses) and attack['clean_correct']==len(clean)
        assert attack['sampled_surviving_correct']==len(clean)-len(witnesses)
        for rec in witnesses.values():
            row=panel[rec['row']];s=stream_of(row,base);x=apply_schedule(s,RetimingSchedule(tuple(rec['shifts'])),1)
            counts,margin=rational_simulate(m,x,row['label']);assert counts==rec['counts'] and margin==F(rec['margin']) and margin<=0;fraction_checks+=1
        records=read(dest/'certificate_records.json');assert len(records)==len(panel)*len(c['evaluation_radii'])
        assert {(r['epsilon'],r['row']) for r in records}=={(e,j) for e in c['evaluation_radii'] for j in range(len(panel))}
        for r in records:
            row=panel[r['row']];s=stream_of(row,base);n=oracle.simulate(s.to_dense(),row['label']);assert r['nominal']==n and r['index']==row['index'] and r['label']==row['label']
            b=r['result']
            if b['status']=='complete':
                complete_calls+=1;value=exact_box_margin(m,b['count_lower'],b['count_upper'],row['label']);assert value==F(b['exact_box_margin']) and b['certified']==(value>F(c['guard']))
                assert value<=F(n['margin']) and all(a<=v<=z for a,v,z in zip(b['count_lower'],n['counts'],b['count_upper']))
                if r['epsilon']==1:
                    for rec in attack['records']:
                        if rec['row']==r['row']:assert value<=F(rec['margin']) and all(a<=v<=z for a,v,z in zip(b['count_lower'],rec['counts'],b['count_upper']))
            else:assert b['certified'] is False
            assert r['certified_correct']==(b['status']=='complete' and b['certified'] and n['prediction']==row['label'])
        arm=dict(training_complete=True,status='evaluation_complete',accuracy=sum(r['prediction']==r['label'] for r in nominal)/len(nominal),validation_n=len(nominal),predicted_classes=len(set(r['prediction'] for r in nominal)),panel_n=len(panel),panel_clean_correct=len(clean),capacity_completion=sum(r['result']['status']=='complete' for r in records)/len(records),certified_epsilon0=sum(r['certified_correct'] for r in records if r['epsilon']==0),certified_epsilon1=sum(r['certified_correct'] for r in records if r['epsilon']==1),attack_completed=attack['completed'],attack_counterexamples=len(witnesses),attack_surviving_correct=len(clean)-len(witnesses),training_seconds=status['seconds'],verification_wall_seconds=sum(r['wall_seconds'] for r in records),model_sha256=sha(dest/'model.json'))
        arms[name]=arm
    baseline=read(prior/'summary.json');baseline=dict(validation=baseline['validation'],panel=[r for r in baseline['panel'] if r['epsilon'] in c['evaluation_radii']],source='Audited prior frozen clean SNN and two linear controls; same representation and development cohort, no extra training.')
    assert summary==summarize(c,arms,baseline)
    result=dict(status='passed',validation_exact_queries=validation_queries,attack_exact_replays=attack_replays,independent_fraction_witnesses=fraction_checks,independent_fraction_nominal=nominal_fraction_checks,complete_capacity_calls=complete_calls,all_arms_retained=True,training_validation_disjoint=True,official_test_evaluated=False,limitations='Finite audit; no universal floating-point deployment guarantee, significance or publication-readiness claim.')
    dump(out/'independent_checks.json',result);print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();check(a.output)
