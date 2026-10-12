"""Small CPU-float64 training harness; certificate calls are per-stream.

Clean forward is vectorized over a fixed-horizon minibatch. Bounds deliberately
reuse the validated single-stream routine, with a mean loss over samples.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from tempocert_snn.bounds.torch_et_ibp import torch_event_transport_ibp, certified_margin_loss
from tempocert_snn.models.lif import LIFLayer, SoftResetLIFClassifier
from tempocert_snn.verification.exhaustive import exhaustive_verify, audit_claim


class _HardSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return (z >= 0).to(z.dtype)

    @staticmethod
    def backward(ctx, grad):
        z, = ctx.saved_tensors
        return grad / (1 + 5 * z.abs()).square()


def batch_logits(model, streams, *, surrogate=False):
    """Hard forward [B,C]; optional fast-sigmoid surrogate only in backward.

    Full gradient through delayed reset; beta and theta remain fixed buffers.
    No padding: mismatched horizons are rejected to avoid extra dynamics.
    """
    if not streams:
        raise ValueError('empty batch')
    if len({s.horizon for s in streams}) != 1:
        raise ValueError('use equal horizons within each minibatch; padding is not supported')
    if any(s.n_lines != model.input_features for s in streams):
        raise ValueError('input line mismatch')
    ref = model.readout_weight
    x = torch.stack([torch.as_tensor(s.to_dense(), dtype=ref.dtype, device=ref.device) for s in streams])
    u = [ref.new_zeros((len(streams), l.out_features)) for l in model.layers]
    sp = [v.clone() for v in u]
    counts = torch.zeros_like(u[-1])
    for t in range(x.shape[1]):
        current = x[:, t]
        for i, layer in enumerate(model.layers):
            u[i] = layer.beta*u[i] + current@layer.weight.T + layer.bias - layer.theta*sp[i]
            z = u[i] - layer.theta
            sp[i] = _HardSpike.apply(z) if surrogate else (z >= 0).to(ref.dtype)
            current = sp[i]
        counts = counts + current
    return counts@model.readout_weight.T + model.readout_bias


def _labels(model, labels, n):
    if len(labels) != n or any(type(y) is not int or not 0 <= y < model.n_classes for y in labels):
        raise ValueError('one integer ground-truth label per stream is required')
    return torch.tensor(labels, dtype=torch.long, device=model.readout_weight.device)


def batch_objective(model, streams, labels, *, epsilon, cert_weight, margin_target=0.0):
    """(1-lambda)*CE + lambda*mean(certified_margin_loss), using true labels."""
    if not math.isfinite(cert_weight) or not 0 <= cert_weight <= 1:
        raise ValueError('cert_weight must lie in [0,1]')
    if type(epsilon) is not int or epsilon < 0:
        raise ValueError('epsilon must be a non-negative integer')
    y = _labels(model, labels, len(streams))
    logits = batch_logits(model, streams, surrogate=True)
    clean = F.cross_entropy(logits, y)
    if cert_weight:
        losses = [certified_margin_loss(torch_event_transport_ibp(
            model, s, epsilon, target_class=label, threshold_relaxation='parallel_linear'
        ), margin_target) for s, label in zip(streams, labels, strict=True)]
        cert = torch.stack(losses).mean()
    else:
        cert = clean.new_zeros(())
    total = (1-cert_weight)*clean + cert_weight*cert
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('non-finite loss')
    return total, {'clean_loss': float(clean.detach()), 'cert_loss': float(cert.detach()),
                   'loss': float(total.detach())}


def train_epoch(model, dataset, optimizer, *, batch_size, epsilon, cert_weight, generator):
    if not dataset or type(batch_size) is not int or batch_size <= 0:
        raise ValueError('nonempty dataset and positive batch_size required')
    order = torch.randperm(len(dataset), generator=generator).tolist()
    sums = dict(clean_loss=0., cert_loss=0., loss=0.)
    model.train()
    for start in range(0, len(order), batch_size):
        rows = [dataset[i] for i in order[start:start+batch_size]]
        optimizer.zero_grad(set_to_none=True)
        loss, stats = batch_objective(model, [r[0] for r in rows], [r[1] for r in rows],
                                     epsilon=epsilon, cert_weight=cert_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise FloatingPointError('non-finite parameter after optimizer step')
        for key in sums:
            sums[key] += stats[key]*len(rows)
    return {k: v/len(dataset) for k,v in sums.items()}


def numpy_snapshot(model):
    def array(t):
        return t.detach().cpu().numpy().copy()
    return SoftResetLIFClassifier(tuple(LIFLayer(array(l.weight), array(l.bias),
        float(l.beta), float(l.theta)) for l in model.layers),
        array(model.readout_weight), array(model.readout_bias))


@torch.no_grad()
def evaluate_tiny(model, dataset, epsilon, *, max_schedules=100000, guard=1e-9):
    """Audit BOTH bounds against complete enumeration; truncation fails closed.

    This numerical oracle check is not outward-rounded formal arithmetic.
    All rates use all labeled samples, never only clean-correct samples.
    """
    if not dataset:
        raise ValueError('empty evaluation set')
    if not math.isfinite(guard) or guard <= 0:
        raise ValueError('guard must be finite and positive')
    model.eval()
    reference = numpy_snapshot(model)
    rows = []
    for stream, label in dataset:
        _labels(model, [label], 1)
        exact = exhaustive_verify(reference, stream, epsilon, reference_class=label,
                                  max_schedules=max_schedules)
        if not exact.exhaustive:
            raise RuntimeError('oracle truncated: evaluation is inconclusive')
        bounds = {}
        for mode in ('interval', 'parallel_linear'):
            result = torch_event_transport_ibp(model, stream, epsilon, target_class=label,
                                               threshold_relaxation=mode, strict_margin_guard=guard)
            margin = float(result.certified_margin)
            if not audit_claim(margin, exact, atol=1e-9).valid:
                raise AssertionError(f'{mode} lower bound exceeds exact worst margin')
            if margin > guard and exact.exact_min_margin <= 0:
                raise AssertionError('false positive certificate')
            bounds[mode] = margin
        pred = int(reference.simulate(stream.to_dense()).predicted_class)
        rows.append(dict(label=label, prediction=pred, clean_correct=pred==label,
                         certified=bounds['interval']>guard and pred==label,
                         exact_robust=exact.exact_min_margin>0,
                         exact_margin=exact.exact_min_margin, **bounds,
                         schedules=exact.schedules_evaluated))
    n = len(rows)
    return dict(n=n, clean_accuracy=sum(r['clean_correct'] for r in rows)/n,
                certified_accuracy=sum(r['certified'] for r in rows)/n,
                exact_robust_accuracy=sum(r['exact_robust'] for r in rows)/n,
                false_positive_certificates=0, audit_complete=True, rows=rows)
