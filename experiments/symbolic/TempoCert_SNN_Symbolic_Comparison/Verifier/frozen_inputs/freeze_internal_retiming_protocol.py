"""Generate/freeze input cases only. No model simulation, LP or outcome selection."""
import hashlib,itertools,json
from pathlib import Path

ROOT=Path('TempoCert_SNN_Internal_Review_Freeze')

class HashDraw:
    def __init__(self,key):self.key=key.encode('ascii');self.counter=0
    def below(self,n):
        limit=2**256-(2**256%n)
        while True:
            data=self.key+b':'+str(self.counter).encode('ascii');self.counter+=1
            value=int.from_bytes(hashlib.sha256(data).digest(),'big')
            if value<limit:return value%n
    def integers(self,lo,hi,count):return [lo+self.below(hi-lo+1) for _ in range(count)]

def generate():
    cases=[]
    for T,beta,eps,signed,seed in itertools.product([7,11],[.5,1.],[1,2],[False,True],[91283,91309]):
        name=f'internal_T{T}_B{int(2*beta)}_Eps{eps}_S{int(signed)}_{seed}'
        rng=HashDraw('TempoCert_internal_v1:'+name);cells=list(range(2*T))
        for i in range(len(cells)-1,0,-1):
            j=rng.below(i+1);cells[i],cells[j]=cells[j],cells[i]
        events=sorted([[c%2,c//2] for c in cells[:4]])
        w=rng.integers(-4 if signed else 0,16,8);b=rng.integers(-2,4,4)
        v=rng.integers(-8,8,12);a=rng.integers(-4,4,3)
        model=dict(layers=[dict(weight=[[q/16. for q in w[i:i+2]] for i in range(0,8,2)],bias=[q/16. for q in b],beta=beta,theta=1.)],
                   readout_weight=[[q/8. for q in v[i:i+4]] for i in range(0,12,4)],readout_bias=[q/8. for q in a])
        cases.append(dict(name=name,horizon=T,lines=2,events=events,epsilon=eps,model=model,
                          factors=dict(T=T,H=4,events=4,beta=beta,epsilon=eps,signed=signed,seed=seed)))
    assert len(cases)==32 and len({c['name'] for c in cases})==32
    return cases

def write_freeze():
    ROOT.mkdir(exist_ok=True)
    cases=generate()
    assert cases==generate()
    for c in cases:
        assert len({tuple(e) for e in c['events']})==4
        assert all(0<=l<2 and 0<=t<c['horizon'] for l,t in c['events'])
    config=dict(protocol_id='internal_count_obbt_v1',independent_replication=False,
                seeds=[91283,91309],horizons=[7,11],betas=[.5,1.],epsilons=[1,2],hidden=4,events=4,lines=2,classes=3,
                lp_seconds=2,total_seconds=180,max_lp_calls=704,max_schedules=10000,expected_cases=32,
                minimum_completion=.9,minimum_gap_reduction=.1,minimum_additional_certificates=2,
                epsilon_rule='Use each case epsilon; there is no global epsilon override.',
                target_rule='Exact nominal winner; smallest class index on ties.',
                prefixes_rule='ceil(T/2) and T, every hidden neuron.',
                schedule_scope='Common symmetric per-case jitter windows; capacity one; unit packets.',
                incomplete_rule='Retain missing cases as abstentions in denominator 32; screen inconclusive if exact coverage incomplete.',
                validity_rule='Every rival lower bound <= its exact optimum, not just zero false positive certificates.',
                additional_controls='Fixed validity controls are outside the 32-case utility denominator.')
    def control(name,T,events,beta,epsilon,weight,bias,readout=None):
        rw=readout if readout is not None else [[1.,0.],[0.,1.],[-.5,-.5]]
        return dict(name=name,horizon=T,lines=2,events=events,epsilon=epsilon,
                    model=dict(layers=[dict(weight=weight,bias=bias,beta=beta,theta=1.)],readout_weight=rw,readout_bias=[0.,0.,0.]))
    controls=[
        control('empty_stream',4,[],1.,1,[[1.,0.],[0.,1.]],[0.,0.]),
        control('zero_jitter',4,[[0,0],[1,3]],.5,0,[[.75,.25],[.25,.75]],[0.,.125]),
        control('inclusive_threshold',4,[[0,0],[0,2]],1.,1,[[1.,0.],[0.,1.]],[0.,0.]),
        control('saturated_capacity',4,[[l,t] for l in range(2) for t in range(4)],.5,2,[[.5,.5],[-.25,1.]],[0.,.125]),
        control('zero_leak',4,[[0,0],[1,2]],0.,2,[[1.,-.25],[-.25,1.]],[0.,0.]),
        control('non_dyadic_objective_rejection',4,[[0,1]],.5,1,[[1.,0.],[0.,1.]],[0.,0.],[[1.,0.],[.1,1.],[-.5,-.5]])]
    controls[-1]['expected_action']='Check all readout pairs before solves: reject nonexact 1.0-0.1 subtraction; no certificate.'
    for n,v in [('frozen_cases.json',cases),('frozen_configuration.json',config),('frozen_controls.json',controls)]:
        (ROOT/n).write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('Frozen 32 cases and six validity controls. No trajectories, LPs or certificate outcomes computed.')

if __name__=='__main__':write_freeze()
