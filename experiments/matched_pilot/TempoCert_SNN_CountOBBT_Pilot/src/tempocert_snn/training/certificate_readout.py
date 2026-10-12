"""Fixed-budget readout objectives using precomputed legal feature pools."""
import copy
import torch
from torch.nn import functional as F
from tempocert_snn.bounds.cached_readout import hidden_fingerprint


def train_head(source,nominal,pools,labels,row_ids,portfolio,*,arm,epochs,lr,batch_size,seed,weight,record=None):
    if arm not in ['clean_head','sampled_head','independent_cert_head','shared_cert_head']:raise ValueError('arm')
    model=copy.deepcopy(source)
    for layer in model.layers:
        for p in layer.parameters():p.requires_grad_(False)
    initial_hidden=hidden_fingerprint(model);opt=torch.optim.Adam([model.readout_weight,model.readout_bias],lr=lr);gen=torch.Generator().manual_seed(seed);history=[];steps=examples=0
    nominal=torch.tensor(nominal,dtype=torch.float64);pools=torch.tensor(pools,dtype=torch.float64);targets=torch.tensor(labels,dtype=torch.long)
    for epoch in range(1,epochs+1):
        order=torch.randperm(len(row_ids),generator=gen).tolist();loss_sum=0.;aux_sum=0.
        for start in range(0,len(order),batch_size):
            slots=order[start:start+batch_size];ids=[row_ids[i] for i in slots];y=targets[ids]
            opt.zero_grad(set_to_none=True);logits=nominal[ids]@model.readout_weight.T+model.readout_bias;clean=F.cross_entropy(logits,y)
            if arm=='clean_head':aux=clean
            elif arm=='sampled_head':
                pool_logits=pools[ids]@model.readout_weight.T+model.readout_bias
                pool_loss=F.cross_entropy(pool_logits.reshape(-1,2),y[:,None].expand(-1,pool_logits.shape[1]).reshape(-1),reduction='none').reshape(len(ids),-1)
                aux=pool_loss.amax(1).mean()
            else:
                result=portfolio.margin(model,ids,y.tolist(),mode='shared' if arm=='shared_cert_head' else 'independent')
                if result['is_certificate']:raise AssertionError('optimization value mislabelled')
                aux=F.softplus(-result['training_margin']).mean()
            loss=(1-weight)*clean+weight*aux
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_([model.readout_weight,model.readout_bias],5.,error_if_nonfinite=True);opt.step()
            if hidden_fingerprint(model)!=initial_hidden:raise AssertionError('hidden drift')
            if not bool(torch.isfinite(model.readout_weight).all()) or not bool(torch.isfinite(model.readout_bias).all()):raise FloatingPointError('nonfinite readout')
            steps+=1;examples+=len(ids);loss_sum+=float(loss.detach())*len(ids);aux_sum+=float(aux.detach())*len(ids)
        if epoch==1 or epoch%20==0 or epoch==epochs:
            with torch.no_grad():
                logits=nominal[row_ids]@model.readout_weight.T+model.readout_bias;accuracy=float((logits.argmax(1)==targets[row_ids]).double().mean())
            r=dict(epoch=epoch,optimizer_steps=steps,examples_seen=examples,loss=loss_sum/len(row_ids),auxiliary_loss=aux_sum/len(row_ids),train_accuracy=accuracy);history.append(r)
            if record is not None:record(model,opt,gen,r)
    return model,dict(history=history,optimizer_steps=steps,examples_seen=examples,final_train_accuracy=history[-1]['train_accuracy'],hidden_unchanged=True,selection='fixed final epoch; no selection/retries; equal updates and data exposure, objective compute differs')
