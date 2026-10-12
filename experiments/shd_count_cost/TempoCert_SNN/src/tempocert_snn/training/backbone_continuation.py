"""Clean-only paired continuation; no verifier or oracle enters optimization."""
import copy
from collections import defaultdict
import torch
from torch.nn import functional as F
from tempocert_snn.training.harness import batch_logits


def horizon_batches(rows,generator,batch_size):
    groups=defaultdict(list)
    for s,y in rows:groups[s.horizon].append((s,y))
    batches=[]
    for horizon in sorted(groups):
        values=groups[horizon];order=torch.randperm(len(values),generator=generator).tolist()
        for start in range(0,len(order),batch_size):batches.append([values[i] for i in order[start:start+batch_size]])
    order=torch.randperm(len(batches),generator=generator).tolist()
    return [batches[i] for i in order]


def training_metrics(model,rows):
    correct=0;loss=0.;gen=torch.Generator().manual_seed(0)
    with torch.no_grad():
        for batch in horizon_batches(rows,gen,6):
            logits=batch_logits(model,[s for s,y in batch],surrogate=False)
            labels=torch.tensor([y for s,y in batch],dtype=torch.long)
            correct+=int((logits.argmax(1)==labels).sum())
            loss+=float(F.cross_entropy(logits,labels,reduction='sum'))
    return dict(n=len(rows),clean_accuracy=correct/len(rows),clean_loss=loss/len(rows))


def continue_clean(source,rows,*,seed,epochs,learning_rate,batch_size,record=None):
    if not rows or epochs<1 or batch_size<1 or learning_rate<=0:raise ValueError('training budget')
    model=copy.deepcopy(source)
    for p in model.parameters():p.requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate);gen=torch.Generator().manual_seed(seed)
    history=[];total_steps=examples=0;initial=training_metrics(model,rows)
    for epoch in range(1,epochs+1):
        total_loss=0.;norms=[];steps=0
        for batch in horizon_batches(rows,gen,batch_size):
            opt.zero_grad(set_to_none=True)
            logits=batch_logits(model,[s for s,y in batch],surrogate=True)
            labels=torch.tensor([y for s,y in batch],dtype=torch.long)
            loss=F.cross_entropy(logits,labels)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):raise FloatingPointError('nonfinite parameters')
            total_loss+=float(loss.detach())*len(batch);norms.append(float(norm));steps+=1;examples+=len(batch)
        total_steps+=steps
        if epoch==1 or epoch%20==0 or epoch==epochs:
            row=dict(epoch=epoch,optimizer_steps=total_steps,examples_seen=examples,mean_step_loss=total_loss/len(rows),max_gradient_norm=max(norms),train=training_metrics(model,rows))
            history.append(row)
            if record is not None:record(model,opt,gen,row)
    return model,dict(initial=initial,final=training_metrics(model,rows),history=history,optimizer_steps=total_steps,examples_seen=examples,selection='fixed final epoch; no validation/test selection or retries')
