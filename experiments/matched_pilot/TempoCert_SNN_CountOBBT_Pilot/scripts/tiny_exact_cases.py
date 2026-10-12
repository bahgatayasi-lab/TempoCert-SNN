"""Fixed dyadic toy suite, exact trace and independent raster enumeration."""
from fractions import Fraction as F
from itertools import combinations,product
import numpy as np
from tempocert_snn.events import EventStream
from tempocert_snn.models.lif import LIFLayer,SoftResetLIFClassifier
from tempocert_snn.threat.retiming import is_legal_retimed_dense
from phase6a_methods import model_dict,load_model


def cases(config):
    def case(name,T,events,w,b,r,rb,beta=.875):
        m=SoftResetLIFClassifier((LIFLayer(np.array(w,dtype=float),np.array(b,dtype=float),beta,1.),),np.array(r,dtype=float),np.array(rb,dtype=float))
        return dict(name=name,horizon=T,lines=2,events=events,model=model_dict(m))
    suite=[
        case('threshold_equality',4,[[0,1],[0,2]],[[.5,0.],[0.,.5]],[0.,0.],[[1.,0.],[0.,1.],[-.5,-.5]],[-.5,0.,-.25],1.),
        case('empty_stream',4,[],[[.5,.25],[.25,.5]],[0.,0.],[[1.,0.],[0.,1.],[-.5,-.5]],[.5,0.,-.25]),
        case('boundary_capacity',4,[[0,0],[0,1],[1,3]],[[.75,.25],[.25,.75]],[0.,.125],[[.5,-.25],[-.5,.75],[.25,.25]],[0.,-.25,-.5]),
        case('signed_weights',6,[[0,1],[1,2],[0,4]],[[.875,-.25],[-.375,.75]],[-.125,.125],[[.5,-.5],[-.25,.75],[.25,.25]],[.25,-.25,0.])]
    rng=np.random.default_rng(config['seed'])
    for i in range(config['random_cases']):
        T=4 if i%2==0 else 6;count=1+i%4;cells=rng.choice(T*2,size=count,replace=False)
        events=sorted([[int(v%2),int(v//2)] for v in cells])
        w=rng.integers(-4,17,size=(2,2))/16;b=rng.integers(-2,5,size=2)/16
        r=rng.integers(-8,9,size=(3,2))/8;rb=rng.integers(-4,5,size=3)/8
        suite.append(case(f'seeded_{i:02d}',T,events,w,b,r,rb,.5 if i%3==0 else .875))
    return suite


def stream_of_case(case):return EventStream.from_pairs(case['horizon'],case['lines'],case['events'])


def trace(model,dense):
    layer=model.layers[0];H=layer.out_features;u=[F(0)]*H;previous=[0]*H;membranes=[];spikes=[]
    for row in dense:
        u=[F(float(layer.beta))*v+sum((F(float(w))*int(x) for w,x in zip(ww,row)),F(float(b)))-F(float(layer.theta))*s for v,ww,b,s in zip(u,layer.weight,layer.bias,previous)]
        previous=[int(v>=F(float(layer.theta))) for v in u];membranes.append(u.copy());spikes.append(previous.copy())
    counts=[sum(row[j] for row in spikes) for j in range(H)]
    logits=[sum((F(float(w))*n for w,n in zip(ww,counts)),F(float(b))) for ww,b in zip(model.readout_weight,model.readout_bias)]
    return membranes,spikes,counts,logits


def feasible_vector(ctx,p,schedule,membranes,spikes):
    assigned=[F(int(t==ctx.stream.events[e].time+schedule.shifts[e])) for e,line,t in ctx.slots]
    return assigned+[v for row in membranes for v in row]+[F(v) for row in spikes for v in row]


def independent_rasters(stream,epsilon):
    options=[]
    for line in range(stream.n_lines):
        count=sum(e.line==line for e in stream.events);options.append(list(combinations(range(stream.horizon),count)))
    keys=set()
    for combination in product(*options):
        dense=np.zeros((stream.horizon,stream.n_lines))
        for line,times in enumerate(combination):dense[list(times),line]=1
        if is_legal_retimed_dense(stream,dense,epsilon):keys.add(dense.astype(np.uint8).tobytes().hex())
    return keys
