"""Three paired continuations with frozen recipes and recorded training exposure."""
import argparse,hashlib,os,time,traceback,platform
from pathlib import Path
import numpy as np
import torch
from phase6b_common import ROOT,read,dump,sha,ranked,check_manifest
from phase6a_methods import load_model,model_dict
from train_phase6b import dense_forward
from retiming_projection import training_candidates
from multiclass_lp import make_context,envelope_margin,select_competitor
from tempocert_snn.events import EventStream
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.training.harness import numpy_snapshot

def stream_from_dense(x):
    tt,ll=np.nonzero(x);return EventStream.from_pairs(x.shape[0],x.shape[1],[(int(l),int(t)) for t,l in zip(tt,ll)])
def norm(gradients):return float(torch.sqrt(sum(g.detach().double().square().sum() for g in gradients)))
def lp_term(model,x,y,c):
    # HiGHS and the local envelope derivative run on a CPU float64 copy.
    cpu=TorchSoftResetLIFClassifier.from_numpy(numpy_snapshot(model),dtype=torch.float64,device='cpu')
    ctx=make_context(cpu,stream_from_dense(x),c['epsilon'],c['lp_trust_radius'])
    other,boxes=select_competitor(cpu,ctx,int(y));start=time.perf_counter()
    margin,record,_,_=envelope_margin(cpu,ctx,int(y),other,c['lp_solver'],c['lp_tolerance'],c['lp_time_limit'])
    loss=torch.nn.functional.softplus(-margin);grads=torch.autograd.grad(loss,tuple(cpu.parameters()))
    if not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('Nonfinite LP gradient.')
    converted=tuple(g.to(device=p.device,dtype=p.dtype) for g,p in zip(grads,model.parameters()))
    record.update(label=int(y),competitor=other,loss=float(loss.detach()),seconds=time.perf_counter()-start,
                  selected_count_box_margin=boxes[other],hidden_gradient_norm=norm([g for (n,_),g in zip(cpu.named_parameters(),grads) if n.startswith('layers.')]),readout_gradient_norm=norm([g for (n,_),g in zip(cpu.named_parameters(),grads) if n.startswith('readout_')]))
    return converted,record

def train_arm(c,base,x,y,ids,certificate_ids,dest,device):
    dest.mkdir(parents=True,exist_ok=False);arm=dest.name
    torch.set_num_threads(2);torch.manual_seed(c['shuffle_seed']);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=TorchSoftResetLIFClassifier.from_numpy(base,dtype=torch.float32,device=device)
    params=tuple(model.parameters());names=[n for n,p in model.named_parameters()]
    initial_hash=sha(ROOT/'inputs/prior6b/models/snn.json');dump(dest/'initial_model.json',model_dict(numpy_snapshot(model)))
    optimizer=torch.optim.Adam(params,lr=c['learning_rate'],weight_decay=c['weight_decay'])
    gen=torch.Generator().manual_seed(c['shuffle_seed']);history=[];updates=[];lp_count=0;steps=0;complete=True;reason=None;scale=0.;calibration=None;started=time.perf_counter()
    # Only declared training IDs enter optimization in this routine.
    try:
        if arm=='certificate_aware':
            calibration_ids=certificate_ids[:20]
            xx=torch.as_tensor(x[calibration_ids],dtype=torch.float32,device=device);yy=torch.as_tensor(y[calibration_ids],dtype=torch.long,device=device)
            ce=torch.nn.functional.cross_entropy(dense_forward(model,xx,True)[0],yy)
            cg=torch.autograd.grad(ce,params);lg,record=lp_term(model,x[certificate_ids[0]],int(y[certificate_ids[0]]),c)
            cn,ln=norm(cg),norm(lg)
            if not (cn>0 and ln>0):raise ArithmeticError('Calibration has zero gradient norm.')
            scale=min(c['certificate_scale_max'],c['certificate_gradient_ratio']*cn/ln)
            calibration=dict(indices=calibration_ids,lp_index=certificate_ids[0],ce_gradient_norm=cn,lp_gradient_norm=ln,fixed_scale=scale,record=record)
            dump(dest/'calibration.json',calibration)
        for epoch in range(1,c['epochs']+1):
            order=[ids[i] for i in torch.randperm(len(ids),generator=gen).tolist()];loss_sum=0.;seen=0
            for a in range(0,len(order),c['batch_size']):
                if time.perf_counter()-started>c['training_seconds_per_arm']:complete=False;reason='training_budget_exhausted';break
                batch=order[a:a+c['batch_size']];xb=torch.as_tensor(x[batch],dtype=torch.float32,device=device);yb=torch.as_tensor(y[batch],dtype=torch.long,device=device)
                before=[p.detach().clone() for p in params];optimizer.zero_grad(set_to_none=True)
                ce=torch.nn.functional.cross_entropy(dense_forward(model,xb,True)[0],yb);clean_loss=float(ce.detach());extra={}
                if arm=='timing_adversarial':
                    attack_ids=batch[:c['attack_batch_size']];ss=[stream_from_dense(x[i]) for i in attack_ids]
                    adversarial,qs=training_candidates(model,ss,y[attack_ids].tolist(),c['epsilon'],c['attack_seed']+steps*1000,c['attack_steps'],c['attack_restarts'])
                    robust=torch.nn.functional.cross_entropy(dense_forward(model,adversarial,True)[0],yb[:len(attack_ids)])
                    loss=(1-c['adversarial_weight'])*ce+c['adversarial_weight']*robust;loss.backward()
                    extra=dict(adversarial_loss=float(robust.detach()),attack_indices=attack_ids,
                        attack_schedule_sha256=hashlib.sha256(str([q.shifts for q in qs]).encode()).hexdigest(),attack_examples=len(attack_ids))
                elif arm=='certificate_aware' and steps%c['certificate_every_updates']==0:
                    cg=torch.autograd.grad(ce,params);idx=certificate_ids[lp_count%len(certificate_ids)]
                    lg,record=lp_term(model,x[idx],int(y[idx]),c);lp_count+=1
                    print('LP update',lp_count,'index',idx,'competitor',record['competitor'],'elapsed',round(time.perf_counter()-started,1),flush=True)
                    for p,clean,cert in zip(params,cg,lg):p.grad=clean+scale*cert
                    extra=dict(certificate_index=idx,lp=record,clean_gradient_norm=norm(cg),scaled_lp_gradient_norm=scale*norm(lg),fixed_scale=scale)
                else:ce.backward()
                gradient_norm=torch.nn.utils.clip_grad_norm_(params,c['gradient_clip'],error_if_nonfinite=True);optimizer.step()
                with torch.no_grad():
                    for name,p,old in zip(names,params,before):
                        if name.startswith('layers.'):p.copy_(old+(p-old).clamp(-c['hidden_max_step'],c['hidden_max_step']))
                if not all(torch.isfinite(p).all() for p in params):raise FloatingPointError('Nonfinite parameter.')
                updates.append(dict(step=steps,epoch=epoch,indices=batch,clean_loss=clean_loss,gradient_norm=float(gradient_norm),**extra));steps+=1;seen+=len(batch);loss_sum+=clean_loss*len(batch)
                dump(dest/'progress.json',dict(completed_steps=steps,lp_updates=lp_count,elapsed_seconds=time.perf_counter()-started))
                if steps%16==0:print(arm,'updates',steps,'elapsed',round(time.perf_counter()-started,1),flush=True)
            history.append(dict(epoch=epoch,complete=seen==len(ids),examples=seen,clean_loss=loss_sum/max(1,seen),seconds=time.perf_counter()-started))
            dump(dest/'history.json',history);dump(dest/'updates.json',updates);torch.save(model.state_dict(),dest/'last_checkpoint.pt')
            print(arm,'epoch',epoch,'examples',seen,'CE',round(loss_sum/max(1,seen),4),'seconds',round(time.perf_counter()-started,1),flush=True)
            if not complete:break
    except Exception as error:
        complete=False;reason=repr(error);dump(dest/'failure.json',dict(error=reason,traceback=traceback.format_exc()))
        print('Arm failed:',arm,reason,flush=True)
    dump(dest/'updates.json',updates);dump(dest/'history.json',history);dump(dest/'model.json',model_dict(numpy_snapshot(model)))
    status=dict(arm=arm,complete=complete and len(history)==c['epochs'] and all(h['complete'] for h in history),reason=reason,
        completed_epochs=sum(h['complete'] for h in history),updates=len(updates),lp_updates=lp_count,seconds=time.perf_counter()-started,
        clean_examples_seen=sum(len(v['indices']) for v in updates),adversarial_examples_seen=sum(v.get('attack_examples',0) for v in updates),
        certificate_gradient_examples=lp_count,calibration_lp_examples=int(calibration is not None),initial_model_sha256=initial_hash,final_model_sha256=sha(dest/'model.json'))
    dump(dest/'status.json',status);return status

def train(config,data,output,device):
    check_manifest()
    c=read(config);data=Path(data);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    split=read(data/'split_frozen.json');prior=read(ROOT/'inputs/prior6b/split_frozen.json')
    if split!=prior:raise ValueError('Prepared split does not match the audited prior split.')
    dataset=np.load(data/'development.npz');x=dataset['x'];y=dataset['labels'];ids=split['indices']['train']
    assert not set(ids)&set(split['indices']['validation'])
    prior_validation=np.load(ROOT/'inputs/prior6b/validation.npz')['x']
    for j,i in enumerate(split['indices']['validation']):
        if not np.array_equal(x[i],prior_validation[j]):raise ValueError('Validation representation changed.')
    needed=(len(ids)+c['batch_size']-1)//c['batch_size']*c['epochs']//c['certificate_every_updates']+2
    ranked_by_class={k:ranked([i for i in ids if int(y[i])==k],c['certificate_selection_seed'],k) for k in range(len(set(y.tolist())))}
    certificate_ids=[ranked_by_class[k][cycle%len(ranked_by_class[k])] for cycle in range((needed+19)//20+1) for k in sorted(ranked_by_class)]
    assert all(i in ids for i in certificate_ids)
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA is unavailable.')
    dump(out/'configuration.json',c);dump(out/'certificate_selection.json',certificate_ids)
    dump(out/'training_protocol.json',dict(configuration_sha256=sha(config),source_manifest_sha256=sha(ROOT/'SOURCE_SHA256.json'),split_sha256=sha(data/'split_frozen.json'),initial_model_sha256=sha(ROOT/'inputs/prior6b/models/snn.json'),certificate_selection='Balanced class cycle, SHA256-ranked official-training indices only',checkpoint_rule='fixed final epoch; all arms retained',official_test_opened=False))
    dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),scipy=__import__('scipy').__version__,device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None))
    base=load_model(ROOT/'inputs/prior6b/models/snn.json');statuses=[]
    for arm in c['arms']:
        statuses.append(train_arm(c,base,x,y,ids,certificate_ids,out/arm,device));dump(out/'training_status.json',statuses)
    print('All continuation attempts recorded.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'configs/phase6b_training.json'));p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args();train(a.config,a.data,a.output,a.device)
