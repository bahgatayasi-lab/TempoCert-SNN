"""Independent finite arithmetic/replay and denominator audit; not a proof."""
import argparse,random
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from phase6b_common import ROOT,read,dump,sha,split_indices,stream_of
from phase6a_methods import load_model,exact_box_margin
from phase6b_oracles import MulticlassDyadicOracle,MulticlassLinearOracle
from evaluate_phase6b import aggregate
from tempocert_snn.verification.rational import rational_simulate
from tempocert_snn.threat.constructive_retiming import ConstructiveRetimer
from tempocert_snn.threat.retiming import apply_schedule

def check(output,engineering_fixture=False):
    out=Path(output);c=read(out/'configuration.json');meta=read(out/'split_frozen.json')
    if not engineering_fixture:assert c==read(ROOT/'configs/phase6b.json'),'Unapproved protocol change.'
    assert meta['indices']==split_indices(meta['labels'],c)
    assert meta['source']==c['source'] and meta['config_sha256']==read(out/'training_protocol.json')['config_sha256']==sha(out/'configuration.json')
    frozen=read(out/'frozen_models.json')
    for name,h in frozen.items():assert sha(out/f'models/{name}.json')==h
    panel=read(out/'panel.json');assert [r['index'] for r in panel]==meta['indices']['panel']
    for r in panel:
        assert r['source']=='official_train' and r['label']==meta['labels'][r['index']] and r['speaker']==meta['speakers'][r['index']]
    model=load_model(out/'models/snn.json');oracles={'snn':MulticlassDyadicOracle(model),**{n:MulticlassLinearOracle(read(out/f'models/{n}.json')) for n in ['count_linear','temporal_linear']}}
    nominal=read(out/'nominal_exact.json');val=np.load(out/'validation.npz')
    assert val['indices'].tolist()==meta['indices']['validation']
    assert val['labels'].tolist()==[meta['labels'][i] for i in val['indices']]
    for name,o in oracles.items():
        expected=[dict(index=int(i),label=int(y),**o.simulate(x,int(y))) for x,y,i in zip(val['x'],val['labels'],val['indices'])]
        assert expected==nominal['validation'][name]
        for j,r in enumerate(panel):
            i=val['indices'].tolist().index(r['index']);x=stream_of(r,c).to_dense();assert np.array_equal(x,val['x'][i])
            assert dict(index=r['index'],label=r['label'],**o.simulate(x,r['label']))==nominal['panel'][name][j]
    # Slow, independent Fraction recurrence at both ends of the stratified panel.
    for j in sorted(set([0,len(panel)-1])):
        r=panel[j];counts,margin=rational_simulate(model,stream_of(r,c).to_dense(),r['label'])
        assert counts==nominal['panel']['snn'][j]['counts'] and margin==F(nominal['panel']['snn'][j]['margin'])
    records=read(out/'certificate_records.json')
    expected={(e,j,m) for e in c['radii'] for j in range(len(panel)) for m in c['methods']}
    assert len(records)==len(expected) and {(r['epsilon'],r['row'],r['method']) for r in records}==expected
    pools={};replays=0;complete=0
    for rec in records:
        j=rec['row'];r=panel[j];eps=rec['epsilon'];method=rec['method'];result=rec['result'];name=method if method.endswith('_linear') else 'snn'
        assert (rec['index'],rec['label'])==(r['index'],r['label'])
        assert rec['clean_correct']==(nominal['panel'][name][j]['prediction']==r['label'])
        if result['status']!='complete':assert result['certified'] is False;continue
        complete+=1;minimum=F(result['exact_box_margin']);assert result['certified']==(minimum>F(c['guard']))
        if name=='snn':assert minimum==exact_box_margin(model,result['count_lower'],result['count_upper'],r['label'])
        else:assert minimum==oracles[name].minimum(stream_of(r,c),eps,r['label'])
        key=(j,eps)
        if key not in pools:
            s=stream_of(r,c);pool=ConstructiveRetimer(s,eps).sample_pool(3,random.Random(c['panel_seed']+j*7+eps))
            pools[key]=[s.to_dense()]+[apply_schedule(s,q,eps) for q in pool]
        for x in pools[key]:
            replay=oracles[name].simulate(x,r['label']);assert minimum<=F(replay['margin'])
            if name=='snn':assert all(a<=v<=b for a,v,b in zip(result['count_lower'],replay['counts'],result['count_upper']))
            replays+=1
    summary=aggregate(c,nominal,records,read(out/'training_status.json'));assert summary==read(out/'summary.json')
    report=dict(status='passed',engineering_fixture=engineering_fixture,validation_examples=len(val['x']),
        certificate_panel_examples=len(panel),complete_calls=complete,planned_calls=len(records),
        replay_checks=replays,independent_fraction_examples=min(2,len(panel)),observed_violations=0,
        official_test_evaluated=False,feasibility_passed=summary['feasibility_passed'],
        limitations='Finite replay and arithmetic checks do not prove universal soundness or Q1 readiness. Incomplete calls remain uncertified; exact-real guarantees do not cover GPU rounding.')
    dump(out/'independent_checks.json',report);print(report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();check(a.output)
