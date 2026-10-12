"""Capacity certificates and bounded adaptive attacks for every retained arm."""
import argparse,os,random,subprocess,sys,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
from phase6b_common import ROOT,read,dump,sha,stream_of
from phase6a_methods import load_model
from phase6b_oracles import MulticlassDyadicOracle
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.threat.constructive_retiming import ConstructiveRetimer
from tempocert_snn.threat.retiming import apply_schedule,is_legal_schedule
from retiming_projection import project
from train_phase6b import dense_forward

@torch.no_grad()
def float_nominal(model,x):return dense_forward(model,x)[0].argmax(1).tolist()

def adaptive_attack(model,oracle,panel,base,c):
    started=time.perf_counter();streams=[stream_of(r,base) for r in panel]
    nom=[oracle.simulate(s.to_dense(),r['label']) for s,r in zip(streams,panel)]
    ids=[i for i,r in enumerate(panel) if nom[i]['prediction']==r['label']]
    pool={i:ConstructiveRetimer(streams[i],1).sample_pool(3,random.Random(base['panel_seed']+i*7+1)) for i in ids}
    records=[];complete=True
    if ids:
        labels=torch.tensor([panel[i]['label'] for i in ids])
        for restart in range(c['evaluation_attack_restarts']):
            qs=[pool[i][restart] for i in ids]
            for step in range(c['evaluation_attack_steps']+1):
                if time.perf_counter()-started>c['evaluation_attack_seconds_per_arm']:complete=False;break
                arrays=[]
                for i,q in zip(ids,qs):
                    assert is_legal_schedule(streams[i],q,1);x=apply_schedule(streams[i],q,1);arrays.append(x)
                    v=oracle.simulate(x,panel[i]['label']);records.append(dict(row=i,index=panel[i]['index'],label=panel[i]['label'],restart=restart,step=step,shifts=list(q.shifts),**v))
                if step==c['evaluation_attack_steps']:break
                x=torch.tensor(np.stack(arrays),dtype=torch.float64,requires_grad=True)
                loss=torch.nn.functional.cross_entropy(dense_forward(model,x,True)[0],labels,reduction='sum')
                gradient=torch.autograd.grad(loss,x)[0].detach().numpy()
                if not np.isfinite(gradient).all():raise FloatingPointError('Nonfinite attack gradient.')
                qs=[project(streams[i],g,1) for i,g in zip(ids,gradient)]
            if not complete:break
    witnesses={}
    for r in records:
        if r['prediction']!=r['label'] and (str(r['row']) not in witnesses or F(r['margin'])<F(witnesses[str(r['row'])]['margin'])):witnesses[str(r['row'])]=r
    return dict(completed=complete,seconds=time.perf_counter()-started,clean_correct=len(ids),exact_queries=len(records),counterexamples=len(witnesses),sampled_surviving_correct=len(ids)-len(witnesses),witnesses=witnesses,records=records,limitation='Failed attacks do not prove robustness; partial attacks are inconclusive for the gate.')

def summarize(c,arms,baseline):
    control=arms.get('clean_continuation',{});g=c['gates'];decisions={}
    all_training_complete=all(arms.get(a,{}).get('training_complete',False) for a in c['arms'])
    for name in ['timing_adversarial','certificate_aware']:
        a=arms.get(name,{})
        checks=dict(all_training_complete=all_training_complete,
            useful_accuracy=a.get('accuracy',-1)>=g['minimum_accuracy'],
            clean_accuracy_preserved=a.get('accuracy',-1)>=control.get('accuracy',1)-g['clean_drop_tolerance'],
            nonconstant=a.get('predicted_classes',0)>=g['minimum_predicted_classes'],
            capacity_completion=a.get('capacity_completion',0)>=g['minimum_capacity_completion'],
            nonzero_certified_correct=a.get('certified_epsilon1',0)>=g['minimum_epsilon1_certified_correct'],
            more_certificates_than_clean=a.get('certified_epsilon1',0)>control.get('certified_epsilon1',0),
            adaptive_attack_completed=a.get('attack_completed',False),
            sampled_survival=a.get('attack_surviving_correct',0)>=g['minimum_attack_surviving_correct'])
        decisions[name]=dict(checks=checks,planning_gate_passed=all(checks.values()))
    return dict(phase='6B corrective training',arms=arms,reused_baselines=baseline,decisions=decisions,
        proceed_to_broader_planning=any(d['planning_gate_passed'] for d in decisions.values()),
        official_test_evaluated=False,publication_readiness_established=False,
        interpretation='One shared initialization, fixed final epochs, previously exposed development data. Report all arms; no significance or universal robustness conclusion from attack survival.')

def evaluate(output):
    out=Path(output);c=read(out/'configuration.json');base=read(ROOT/'configs/phase6b.json');prior=ROOT/'inputs/prior6b'
    panel=read(prior/'panel.json');val=np.load(prior/'validation.npz');arms={};torch.set_num_threads(2)
    env=dict(os.environ);env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for name in c['arms']:
        dest=out/name
        if not (dest/'status.json').exists():arms[name]=dict(training_complete=False,status='training_missing');continue
        status=read(dest/'status.json')
        if not status['complete']:
            arms[name]=dict(training_complete=False,status='training_incomplete',reason=status['reason'],training_seconds=status['seconds']);continue
        m=load_model(dest/'model.json');oracle=MulticlassDyadicOracle(m);nominal=[]
        for x,y,i in zip(val['x'],val['labels'],val['indices']):nominal.append(dict(index=int(i),label=int(y),**oracle.simulate(x,int(y))))
        dump(dest/'nominal_exact.json',nominal)
        tm=TorchSoftResetLIFClassifier.from_numpy(m,dtype=torch.float64,device='cpu')
        for param in tm.parameters():param.requires_grad_(False)
        attack=adaptive_attack(tm,oracle,panel,base,c);dump(dest/'adaptive_attack.json',attack)
        # Reuse the unchanged Phase 6B single-call worker with a per-arm input folder.
        worker=dest/'verification';worker.mkdir(exist_ok=True);dump(worker/'configuration.json',dict(base,worker_seconds=c['worker_seconds'],worker_memory_mib=c['worker_memory_mib']))
        dump(worker/'panel.json',panel);dump(worker/'models/snn.json',read(dest/'model.json'))
        deadline=time.monotonic()+c['verification_seconds_per_arm'];records=[]
        for eps in c['evaluation_radii']:
            for j,r in enumerate(panel):
                nominal_row=oracle.simulate(stream_of(r,base).to_dense(),r['label']);filename=worker/f'calls/{eps}_{j:02d}.json';filename.parent.mkdir(exist_ok=True)
                remaining=deadline-time.monotonic();t=time.perf_counter()
                if remaining<=0:result=dict(status='global_budget_exhausted',certified=False)
                else:
                    try:
                        with filename.with_suffix('.log').open('w') as log:
                            proc=subprocess.run([sys.executable,str(ROOT/'scripts/phase6b_worker.py'),'--output',str(worker.resolve()),'--method','capacity_transport','--row',str(j),'--epsilon',str(eps),'--destination',str(filename.resolve())],stdout=log,stderr=subprocess.STDOUT,timeout=min(c['worker_seconds'],remaining),env=env)
                        result=read(filename) if proc.returncode==0 and filename.exists() else dict(status='worker_error',certified=False,exit_code=proc.returncode)
                    except subprocess.TimeoutExpired:result=dict(status='timeout',certified=False)
                if result['status']!='complete':result['certified']=False
                certified=result['status']=='complete' and result['certified'] and nominal_row['prediction']==r['label']
                if eps==1 and certified and str(j) in attack['witnesses']:raise AssertionError('Certificate contradicted by exact witness.')
                row=dict(row=j,index=r['index'],label=r['label'],epsilon=eps,nominal=nominal_row,certified_correct=certified,result=result,wall_seconds=time.perf_counter()-t)
                records.append(row);dump(filename,result);dump(dest/'certificate_records.json',records)
            print(name,'completed certificate radius',eps,flush=True)
        arm=dict(training_complete=True,status='evaluation_complete',accuracy=sum(r['prediction']==r['label'] for r in nominal)/len(nominal),validation_n=len(nominal),predicted_classes=len(set(r['prediction'] for r in nominal)),panel_n=len(panel),panel_clean_correct=attack['clean_correct'],capacity_completion=sum(r['result']['status']=='complete' for r in records)/len(records),certified_epsilon0=sum(r['certified_correct'] for r in records if r['epsilon']==0),certified_epsilon1=sum(r['certified_correct'] for r in records if r['epsilon']==1),attack_completed=attack['completed'],attack_counterexamples=attack['counterexamples'],attack_surviving_correct=attack['sampled_surviving_correct'],training_seconds=status['seconds'],verification_wall_seconds=sum(r['wall_seconds'] for r in records),model_sha256=sha(dest/'model.json'))
        arms[name]=arm;dump(out/'evaluation_progress.json',arms);print(name,arm,flush=True)
    prior_summary=read(prior/'summary.json');baseline=dict(validation=prior_summary['validation'],panel=[r for r in prior_summary['panel'] if r['epsilon'] in c['evaluation_radii']],source='Audited prior frozen clean SNN and two linear controls; same representation and development cohort, no extra training.')
    dump(out/'summary.json',summarize(c,arms,baseline));print('All retained arms evaluated.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();evaluate(a.output)
