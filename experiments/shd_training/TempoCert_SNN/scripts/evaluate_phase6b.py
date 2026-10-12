"""Frozen development evaluation; all failures remain in their denominators."""
import argparse, os, subprocess, sys, time
from collections import Counter
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from phase6b_common import ROOT,read,dump,sha,stream_of
from phase6a_methods import load_model
from phase6b_oracles import MulticlassDyadicOracle,MulticlassLinearOracle

def aggregate(c,nominal,records,training):
    full={}
    for name in ['snn','count_linear','temporal_linear']:
        rr=nominal['validation'][name];n=len(rr)
        full[name]=dict(n=n,accuracy=sum(r['prediction']==r['label'] for r in rr)/n,
            predicted_classes=len(set(r['prediction'] for r in rr)),
            class_recall=[sum(r['prediction']==y for r in rr if r['label']==y)/sum(r['label']==y for r in rr) for y in range(c['classes'])])
    panel=[]
    for eps in c['radii']:
        for method in c['methods']:
            rr=[r for r in records if r['epsilon']==eps and r['method']==method];n=len(rr)
            good=[r for r in rr if r['result']['status']=='complete']
            certified=sum(r['clean_correct'] and r['result']['certified'] for r in rr)
            panel.append(dict(epsilon=eps,method=method,n=n,complete=len(good),certified_correct=certified,
                certified_correct_fraction=certified/n,clean_accuracy=sum(r['clean_correct'] for r in rr)/n,
                status_counts=dict(Counter(r['result']['status'] for r in rr)),
                total_wall_seconds=sum(r['wall_seconds'] for r in rr),
                mean_seconds_complete=sum(r['result']['seconds'] for r in good)/len(good) if good else None))
    cap=[r for r in records if r['method']=='capacity_transport'];nonzero=next(v for v in panel if v['method']=='capacity_transport' and v['epsilon']==1)
    g=c['gates'];checks=dict(fixed_training_complete=training['complete'],
        useful_clean_accuracy=full['snn']['accuracy']>=g['minimum_validation_accuracy'],
        nonconstant_predictions=full['snn']['predicted_classes']>=g['minimum_predicted_classes'],
        capacity_completion=sum(r['result']['status']=='complete' for r in cap)/len(cap)>=g['minimum_capacity_completion'],
        nonzero_certified_correctness=nonzero['certified_correct']>=g['minimum_epsilon1_certified_correct'])
    return dict(phase='6B',status='evaluation_complete',validation=full,panel=panel,
        training=training,feasibility_checks=checks,feasibility_passed=all(checks.values()),
        decision='Proceed to planning a frozen broader comparison only after audit passes.' if all(checks.values()) else 'Stop automatic expansion; diagnose the failed gate before any further training.',
        official_test_evaluated=False,publication_readiness_established=False,
        interpretation='One seed; 20 development panel examples. Planning thresholds are not significance or publication criteria. Certificates apply to the exact-real model after preprocessing. Float32 predictions are reported separately.')

def evaluate(output):
    out=Path(output);c=read(out/'configuration.json');frozen=read(out/'frozen_models.json')
    for name,h in frozen.items():
        if sha(out/f'models/{name}.json')!=h:raise ValueError('Frozen model changed.')
    oracles={'snn':MulticlassDyadicOracle(load_model(out/'models/snn.json')),
             **{name:MulticlassLinearOracle(read(out/f'models/{name}.json')) for name in ['count_linear','temporal_linear']}}
    val=np.load(out/'validation.npz');nominal=dict(validation={name:[] for name in oracles},panel={name:[] for name in oracles})
    started=time.perf_counter()
    for j,(x,y,i) in enumerate(zip(val['x'],val['labels'],val['indices'])):
        for name,o in oracles.items():nominal['validation'][name].append(dict(index=int(i),label=int(y),**o.simulate(x,int(y))))
        if (j+1)%100==0:print('Exact validation:',j+1,'/',len(val['x']),flush=True)
    for r in read(out/'panel.json'):
        x=stream_of(r,c).to_dense()
        for name,o in oracles.items():nominal['panel'][name].append(dict(index=r['index'],label=r['label'],**o.simulate(x,r['label'])))
    dump(out/'nominal_exact.json',nominal)
    torch=read(out/'torch_validation.json')
    parity={name:sum(a['prediction']!=b for a,b in zip(nominal['validation'][name],torch['predictions'][name])) for name in oracles}
    parity['snn_count_mismatches']=sum(a['counts']!=b for a,b in zip(nominal['validation']['snn'],torch['snn_counts']))
    dump(out/'arithmetic_parity.json',dict(mismatches=parity,scope='Nominal observations only. Exact-real certification does not certify float32/GPU execution.'))
    print('Exact nominal evaluation seconds:',round(time.perf_counter()-started,2),flush=True)
    records=[];deadline=time.monotonic()+c['verification_seconds'];env=dict(os.environ)
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    # Epsilon-first order guarantees a clear record when the global budget is exhausted.
    for eps in c['radii']:
        for j,r in enumerate(read(out/'panel.json')):
            for method in c['methods']:
                name=method if method.endswith('_linear') else 'snn';nom=nominal['panel'][name][j]
                dest=out/f'calls/{eps}_{j:02d}_{method}.json';dest.parent.mkdir(exist_ok=True)
                remaining=deadline-time.monotonic();tick=time.perf_counter()
                if not read(out/'training_status.json')['complete']:result=dict(status='training_incomplete',certified=False)
                elif remaining<=0:result=dict(status='global_budget_exhausted',certified=False)
                else:
                    args=[sys.executable,str(ROOT/'scripts/phase6b_worker.py'),'--output',str(out.resolve()),'--method',method,'--row',str(j),'--epsilon',str(eps),'--destination',str(dest.resolve())]
                    try:
                        with dest.with_suffix('.log').open('w') as log:
                            run=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=min(c['worker_seconds'],remaining),env=env)
                        result=read(dest) if run.returncode==0 and dest.exists() else dict(status='worker_error',certified=False,exit_code=run.returncode)
                    except subprocess.TimeoutExpired:result=dict(status='timeout',certified=False)
                if result['status']!='complete':result['certified']=False
                row=dict(row=j,index=r['index'],label=r['label'],epsilon=eps,method=method,
                    clean_correct=nom['prediction']==r['label'],result=result,wall_seconds=time.perf_counter()-tick)
                dump(dest,result);records.append(row);dump(out/'certificate_records.json',records)
            print(f'Certificates: radius={eps}, row={j+1}/{len(nominal["panel"]["snn"])}',flush=True)
    summary=aggregate(c,nominal,records,read(out/'training_status.json'))
    dump(out/'summary.json',summary)
    print('Feasibility checks:',summary['feasibility_checks'],flush=True)
    print(summary['decision'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();evaluate(a.output)
