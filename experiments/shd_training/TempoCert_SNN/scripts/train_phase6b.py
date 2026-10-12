"""One fixed-budget clean SNN plus count and temporal linear controls."""
import argparse, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from phase6b_common import ROOT, read, dump, sha
from phase6a_methods import model_dict
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.training.harness import _HardSpike, numpy_snapshot

def dense_forward(model, x, surrogate=False):
    l=model.layers[0];u=x.new_zeros((len(x),l.out_features));s=torch.zeros_like(u);counts=torch.zeros_like(u)
    for t in range(x.shape[1]):
        u=l.beta*u+x[:,t]@l.weight.T+l.bias-l.theta*s
        z=u-l.theta;s=_HardSpike.apply(z) if surrogate else (z>=0).to(x.dtype)
        counts=counts+s
    return counts@model.readout_weight.T+model.readout_bias,counts

def features(x,block): return x.reshape(len(x),x.shape[1]//block,block,x.shape[2]).sum(2).flatten(1)/block

def train(config,data,output,device):
    c=read(config);out=Path(output);out.mkdir(parents=True,exist_ok=True);data=Path(data)
    meta=read(data/'split_frozen.json');report=read(data/'preprocessing_report.json')
    if meta['config_sha256']!=sha(config) or report['dataset_sha256']!=sha(data/'development.npz'):raise ValueError('Data/config mismatch.')
    dataset=np.load(data/'development.npz');x=dataset['x'];y=dataset['labels'];ids=meta['indices']
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable.')
    torch.set_num_threads(2);torch.manual_seed(c['model_seed']);torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(c['model_seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=TorchSoftResetLIFClassifier(c['lines'],[c['hidden']],c['classes'],[c['beta']],[c['theta']],dtype=torch.float32,device=device)
    with torch.no_grad():
        model.layers[0].weight.normal_(0,.12);model.layers[0].bias.zero_()
        model.readout_weight.normal_(0,.02);model.readout_bias.zero_()
    controls={name:nn.Linear((c['horizon']//block)*c['lines'],c['classes'],device=device) for name,block in [('count_linear',c['horizon']),('temporal_linear',c['temporal_block'])]}
    models={'snn':model,**controls};blocks={'count_linear':c['horizon'],'temporal_linear':c['temporal_block']}
    opts={name:torch.optim.Adam(m.parameters(),lr=c['learning_rate'] if name=='snn' else c['linear_learning_rate'],weight_decay=c['weight_decay']) for name,m in models.items()}
    train_ids=np.array(ids['train']);xt=torch.as_tensor(x[train_ids],dtype=torch.float32,device=device);yt=torch.as_tensor(y[train_ids],dtype=torch.long,device=device)
    cf={name:features(xt,block) for name,block in blocks.items()}
    gen=torch.Generator().manual_seed(c['batch_seed']);start=time.perf_counter();history=[];complete=True
    environment=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,device=device,dtype='float32',cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if device=='cuda' else None)
    dump(out/'environment.json',environment);dump(out/'configuration.json',c)
    dump(out/'training_protocol.json',dict(config_sha256=sha(config),data_report=report,split_sha256=sha(data/'split_frozen.json'),selection='fixed final epoch; no validation checkpoint selection',training_semantics='Torch float32 forward, fast-sigmoid backward, full delayed-reset gradient',certificate_semantics='exact-real frozen stored parameters, not GPU arithmetic'))
    for epoch in range(1,c['epochs']+1):
        order=torch.randperm(len(xt),generator=gen).tolist();losses={k:0. for k in models};seen=0
        for a in range(0,len(order),c['batch_size']):
            if time.perf_counter()-start>c['training_seconds']:complete=False;break
            ix=order[a:a+c['batch_size']];n=len(ix)
            for name,m in models.items():
                opts[name].zero_grad(set_to_none=True)
                logits=dense_forward(model,xt[ix],True)[0] if name=='snn' else m(cf[name][ix])
                loss=nn.functional.cross_entropy(logits,yt[ix])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss.')
                loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opts[name].step()
                losses[name]+=float(loss.detach())*n
            seen+=n
        history.append(dict(epoch=epoch,examples=seen,complete=seen==len(xt),loss={k:v/max(seen,1) for k,v in losses.items()},seconds=time.perf_counter()-start))
        dump(out/'training_history.json',history)
        torch.save({name:m.state_dict() for name,m in models.items()},out/'last_checkpoint.pt')
        print(f'Epoch {epoch}/{c["epochs"]}: examples={seen}, SNN CE={losses["snn"]/max(seen,1):.4f}, elapsed={time.perf_counter()-start:.1f}s',flush=True)
        if not complete:break
    completed_epochs=sum(h['complete'] for h in history)
    dump(out/'training_status.json',dict(complete=complete and completed_epochs==c['epochs'],completed_epochs=completed_epochs,seconds=time.perf_counter()-start))
    # Export even interrupted fits for diagnosis; they never satisfy the fixed-budget gate.
    dump(out/'models/snn.json',model_dict(numpy_snapshot(model)))
    for name,m in controls.items():
        block=blocks[name]
        dump(out/f'models/{name}.json',dict(horizon=c['horizon'],lines=c['lines'],block=block,
             weight=(m.weight.detach().cpu().numpy().astype(np.float64)/block).tolist(),bias=m.bias.detach().cpu().numpy().astype(np.float64).tolist()))
    # Small, predefined certificate panel. The other validation data remain development data.
    rows=read(data/'development_rows.json');panel=[]
    for i in ids['panel']:
        tt,ll=np.nonzero(x[i]);panel.append(dict(rows[i],events=[[int(l),int(t)] for t,l in zip(tt,ll)]))
    dump(out/'panel.json',panel);dump(out/'split_frozen.json',meta)
    dump(out/'preprocessing_report.json',report);dump(out/'preprocessing_rows.json',rows)
    np.savez_compressed(out/'validation.npz',x=x[ids['validation']],labels=y[ids['validation']],indices=np.array(ids['validation']))
    # Float32 forward output is explicitly separate from the exact-real evaluation.
    predictions={k:[] for k in models};counts=[]
    with torch.no_grad():
        for a in range(0,len(ids['validation']),c['batch_size']):
            z=torch.as_tensor(x[ids['validation'][a:a+c['batch_size']]],dtype=torch.float32,device=device)
            logits,sc=dense_forward(model,z);predictions['snn']+=logits.argmax(1).cpu().tolist();counts+=sc.cpu().to(torch.int64).tolist()
            for name,m in controls.items():predictions[name]+=m(features(z,blocks[name])).argmax(1).cpu().tolist()
    dump(out/'torch_validation.json',dict(predictions=predictions,snn_counts=counts))
    dump(out/'frozen_models.json',{name:sha(out/f'models/{name}.json') for name in models})
    print('Training/export complete. Official-test data were not opened.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'configs/phase6b.json'));p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);a=p.parse_args();train(a.config,a.data,a.output,a.device)
