"""Phase 1E: representation, learnability, and numerical bound-gap diagnostics."""
import torch
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier
from tempocert_snn.training.harness import batch_logits, evaluate_tiny

# Predefined sequence; only successive rows isolate a named change.
CONFIGS = {
    'original': dict(width=4, beta=.7, low=-.3, high=1.3, bias=.05, readout_std=.3),
    'width_only': dict(width=32, beta=.7, low=-.3, high=1.3, bias=.05, readout_std=.3),
    'width_and_leak': dict(width=32, beta=.85, low=-.3, high=1.3, bias=.05, readout_std=.3),
    'candidate': dict(width=32, beta=.85, low=0., high=1., bias=0., readout_std=.1),
}


def build_model(name, seed):
    c = CONFIGS[name]
    torch.manual_seed(seed)
    m = TorchSoftResetLIFClassifier(2,[c['width']],2,[c['beta']],[1.])
    with torch.no_grad():
        m.layers[0].weight.uniform_(c['low'],c['high'])
        if c['bias']:
            m.layers[0].bias.uniform_(-c['bias'],c['bias'])
        m.readout_weight.normal_(0,c['readout_std'])
    return m


def constructive_witness():
    """Hand-set expressivity control; never presented as a trained solution.

    For legal inter-event gaps d=1..7, beta=.98, a=.916, b=.1:
    a*beta**d+b < 1, whereas b*beta**d+a > 1.
    Both first events stay below threshold. The two mirrored neurons therefore
    encode opposite event orders with one spike versus zero. Biases are zero.
    """
    m=TorchSoftResetLIFClassifier(2,[2],2,[.98],[1.])
    with torch.no_grad():
        m.layers[0].weight.copy_(torch.tensor([[.1,.916],[.916,.1]],dtype=torch.float64))
        m.readout_weight.copy_(torch.eye(2,dtype=torch.float64))
    return m


@torch.no_grad()
def representation_report(model, rows):
    if not rows:
        raise ValueError('empty dataset')
    streams=[s for s,y in rows]
    labels=torch.tensor([y for s,y in rows])
    counts=torch.stack([model.simulate(torch.tensor(s.to_dense(),dtype=model.state_dtype,
                        device=model.readout_weight.device)).spike_counts.cpu() for s in streams])
    logits=batch_logits(model,streams).cpu()
    predicted=logits.argmax(1)
    # Identical spike counts across opposite classes cannot be separated by ANY readout.
    opposite=labels[:,None]!=labels[None,:]
    identical=(counts[:,None,:]==counts[None,:,:]).all(-1)
    cross_pairs=int(opposite.sum().item())//2
    collisions=int((opposite & identical).sum().item())//2
    return dict(n=len(rows),accuracy=float((predicted==labels).double().mean()),
        distinct_count_vectors=int(torch.unique(counts,dim=0).shape[0]),
        cross_class_pairs=cross_pairs,cross_class_count_collisions=collisions,
        cross_class_collision_rate=collisions/cross_pairs if cross_pairs else None,
        silent_neurons=int((counts==0).all(0).sum()),hidden_width=int(counts.shape[1]),
        predictions=predicted.tolist(),labels=labels.tolist(),spike_counts=counts.tolist())


def bound_report(model, rows, epsilon):
    r=evaluate_tiny(model,rows,epsilon)
    for row in r['rows']:
        row['interval_gap']=row['exact_margin']-row['interval']
        row['parallel_linear_gap']=row['exact_margin']-row['parallel_linear']
    r['mean_interval_gap']=sum(x['interval_gap'] for x in r['rows'])/len(rows)
    r['mean_parallel_linear_gap']=sum(x['parallel_linear_gap'] for x in r['rows'])/len(rows)
    r['exact_robust_but_uncertified']=sum(x['exact_robust'] and not x['certified'] for x in r['rows'])
    return r
