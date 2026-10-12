"""Legality-checked sampled retiming training; no exhaustive oracle or bound loss."""
import copy,random,math
import torch
from torch.nn import functional as F
from tempocert_snn.events import EventStream
from tempocert_snn.threat.retiming import RetimingSchedule,allowed_shifts,is_legal_schedule
from tempocert_snn.training.harness import batch_logits
from tempocert_snn.training.backbone_continuation import horizon_batches,training_metrics


def sample_candidates(stream,epsilon,count,rng,*,max_attempts=128):
    if type(epsilon) is not int or epsilon<0 or type(count) is not int or count<1 or max_attempts<1:raise ValueError('sampling budget')
    values=[(stream,RetimingSchedule((0,)*len(stream.events)))]
    choices=[allowed_shifts(e,stream.horizon,epsilon) for e in stream.events];fallbacks=0
    for _ in range(count):
        for attempt in range(max_attempts):
            q=RetimingSchedule(tuple(rng.choice(opts) for opts in choices))
            if is_legal_schedule(stream,q,epsilon):break
        else:q=RetimingSchedule((0,)*len(stream.events));fallbacks+=1
        candidate=EventStream.from_pairs(stream.horizon,stream.n_lines,q.destinations(stream))
        values.append((candidate,q))
    return values,fallbacks


def choose_candidates(model,batch,pools,*,robust):
    # Every arm scores the same number of hard-forward slots with no gradient.
    # The control fills them with repeated nominal streams, not retimed inputs.
    scored=[candidate if robust else stream for (stream,y),pool in zip(batch,pools) for candidate,q in pool]
    targets=[y for (stream,y),pool in zip(batch,pools) for candidate,q in pool]
    with torch.no_grad():
        logits=batch_logits(model,scored,surrogate=False)
        losses=F.cross_entropy(logits,torch.tensor(targets,dtype=torch.long),reduction='none').reshape(len(batch),len(pools[0]))
        index=losses.argmax(1).tolist()
    selected=[pool[j][0] if robust else stream for (stream,y),pool,j in zip(batch,pools,index)]
    nonnominal=sum(any(v!=0 for v in pool[j][1].shifts) for pool,j in zip(pools,index)) if robust else 0
    return selected,dict(max_pool_loss=float(losses.max(1).values.mean()),nominal_pool_loss=float(losses[:,0].mean()),selected_nonnominal=nonnominal)


def continue_sampled(source,rows,*,seed,attack_seed,epochs,learning_rate,batch_size,random_candidates,adversarial_weight,robust,record=None):
    if (not rows or epochs<1 or batch_size<1 or random_candidates<1 or not math.isfinite(learning_rate) or learning_rate<=0 or not 0<=adversarial_weight<=1):raise ValueError('training budget')
    model=copy.deepcopy(source)
    for p in model.parameters():p.requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate);gen=torch.Generator().manual_seed(seed);rng=random.Random(attack_seed)
    initial=training_metrics(model,rows);history=[];total_steps=examples=scored=gradient_slots=selected_count=fallbacks=0
    for epoch in range(1,epochs+1):
        total_loss=0.;epoch_max=[];norms=[]
        for batch in horizon_batches(rows,gen,batch_size):
            pools=[]
            for stream,y in batch:
                pool,failed=sample_candidates(stream,1,random_candidates,rng);pools.append(pool);fallbacks+=failed
            selected,attack=choose_candidates(model,batch,pools,robust=robust)
            opt.zero_grad(set_to_none=True)
            streams=[s for s,y in batch]+selected;labels=torch.tensor([y for s,y in batch]*2,dtype=torch.long)
            logits=batch_logits(model,streams,surrogate=True);losses=F.cross_entropy(logits,labels,reduction='none')
            clean=losses[:len(batch)].mean();chosen=losses[len(batch):].mean();loss=(1-adversarial_weight)*clean+adversarial_weight*chosen
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):raise FloatingPointError('nonfinite parameters')
            total_steps+=1;examples+=len(batch);scored+=len(batch)*(random_candidates+1);gradient_slots+=2*len(batch);selected_count+=attack['selected_nonnominal']
            total_loss+=float(loss.detach())*len(batch);epoch_max.append(attack['max_pool_loss']);norms.append(float(norm))
        if epoch==1 or epoch%20==0 or epoch==epochs:
            row=dict(epoch=epoch,optimizer_steps=total_steps,examples_seen=examples,candidate_forward_example_slots=scored,gradient_example_slots=gradient_slots,selected_nonnominal=selected_count,sampling_fallbacks=fallbacks,mean_step_loss=total_loss/len(rows),mean_max_pool_loss=sum(epoch_max)/len(epoch_max),max_gradient_norm=max(norms),train=training_metrics(model,rows))
            history.append(row)
            if record is not None:record(model,opt,gen,rng,row)
    return model,dict(initial=initial,final=training_metrics(model,rows),history=history,optimizer_steps=total_steps,examples_seen=examples,candidate_forward_example_slots=scored,gradient_example_slots=gradient_slots,selected_nonnominal=selected_count,sampling_fallbacks=fallbacks,selection='fixed final epoch; no validation/test selection or retries',training_policy='half nominal CE plus half selected-candidate CE; sampled pool is an empirical training attack, not exhaustive or a certificate')
