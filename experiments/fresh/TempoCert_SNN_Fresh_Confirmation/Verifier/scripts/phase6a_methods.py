"""Same-semantics verifier baselines; not implementations of S-IBP/S-CROWN."""
import json
import math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from tempocert_snn.models.lif import LIFLayer, SoftResetLIFClassifier
from tempocert_snn.bounds.polynomial_transport import (
    down, up, add, sub, scale, linear, _count_envelope,
    polynomial_transport_bound,
)


def load_model(path):
    d = json.loads(Path(path).read_text())
    return SoftResetLIFClassifier(tuple(LIFLayer(np.array(l['weight']), np.array(l['bias']), l['beta'], l['theta']) for l in d['layers']), np.array(d['readout_weight']), np.array(d['readout_bias']))


def model_dict(m):
    return {'layers': [{'weight': l.weight.tolist(), 'bias': l.bias.tolist(), 'beta': l.beta, 'theta': l.theta} for l in m.layers], 'readout_weight': m.readout_weight.tolist(), 'readout_bias': m.readout_bias.tolist()}


def exact_box_margin(model, low, high, target):
    margins = []
    for k in range(model.n_classes):
        if k == target:
            continue
        value = F(float(model.readout_bias[target])) - F(float(model.readout_bias[k]))
        for j, (a, b) in enumerate(zip(low, high)):
            w = F(float(model.readout_weight[target, j])) - F(float(model.readout_weight[k, j]))
            value += w * (a if w >= 0 else b)
        margins.append(value)
    return min(margins)


def finish(model, lows, highs, target, guard, **metadata):
    # A Fraction support removes only readout arithmetic error, not count-box looseness.
    margin = exact_box_margin(model, lows, highs, target)
    return {'status': 'complete', 'count_lower': list(map(int, lows)), 'count_upper': list(map(int, highs)), 'exact_box_margin': str(margin), 'certified': margin > F(guard), 'target_class': target, **metadata}


def independent_profiles(stream, epsilon, beta):
    """One assignment per event, without destination capacity constraints."""
    T = stream.horizon
    pl = np.ones(T); pu = np.ones(T)
    for k in range(1, T):
        pl[k], pu[k] = scale((pl[k-1], pu[k-1]), beta)
    cl = np.zeros((2*T, T)); cu = cl.copy()
    for t in range(T):
        cl[t, :t+1] = pl[t::-1]; cu[t, :t+1] = pu[t::-1]
    cl[T:] = np.eye(T); cu[T:] = np.eye(T)
    lo = np.zeros((2*T, stream.n_lines)); hi = lo.copy()
    for event in stream.events:
        left, right = max(0, event.time-epsilon), min(T, event.time+epsilon+1)
        a = cl[:, left:right].min(axis=1); b = cu[:, left:right].max(axis=1)
        lo[:, event.line], hi[:, event.line] = add((lo[:, event.line], hi[:, event.line]), (a, b))
    return lo[:T], hi[:T], lo[T:], hi[T:]


def raster_bounds(stream, epsilon):
    # Any legal raster is in this box. Event counts and temporal dependence are relaxed.
    lo = np.zeros((stream.horizon, stream.n_lines)); hi = lo.copy()
    for event in stream.events:
        a = max(0, event.time-epsilon); b = min(stream.horizon-1, event.time+epsilon)
        hi[a:b+1, event.line] = 1
        if a == b:
            lo[a, event.line] = 1
    return lo, hi


def bound(method, model, stream, epsilon, target, config):
    if len(model.layers) != 1 or stream.n_lines != model.input_features:
        raise ValueError('One matching LIF layer is required.')
    if type(epsilon) is not int or epsilon < 0 or type(target) is not int or not 0 <= target < model.n_classes:
        raise ValueError('Invalid radius or target.')
    guard = config['guard']
    if not math.isfinite(guard) or guard <= 0:
        raise ValueError('Positive finite guard required.')
    if method == 'capacity_transport':
        original = polynomial_transport_bound(model, stream, epsilon, target, guard=guard, max_support_cells=config['max_support_cells'], max_count_cells=config['max_count_cells'])
        if original['status'] != 'complete':
            return original
        result = finish(model, original['count_lower'], original['count_upper'], target, guard, original_outward_lower_margin=original['lower_margin'], support_cells=original['support_cells'], count_states_processed=original['count_states_processed'])
        assert F(original['lower_margin']) <= F(result['exact_box_margin'])
        return result
    if method not in ['raster_ibp', 'independent_event_transport']:
        raise ValueError('Unknown method.')
    l = model.layers[0]; T = stream.horizon; H = l.out_features
    # Shared conservative work refusal prevents a failed call from becoming a certificate.
    if 2*len(stream.events)*T*T > config['max_support_cells'] or H*(T+1)*(T+2) > config['max_count_cells']:
        return {'status': 'resource_limit', 'certified': False, 'exact_box_margin': None}
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            if method == 'raster_ibp':
                xl, xu = raster_bounds(stream, epsilon)
                dl, du = linear(l.weight, l.bias, xl, xu)
                ul = np.zeros(H); uu = ul.copy(); sl = ul.copy(); su = ul.copy()
                counts_lo = np.zeros(H, dtype=int); counts_hi = counts_lo.copy()
                for t in range(T):
                    ul, uu = sub(add(scale((ul, uu), l.beta), (dl[t], du[t])), scale((sl, su), l.theta))
                    if not np.all(np.isfinite(ul)) or not np.all(np.isfinite(uu)):
                        raise FloatingPointError('Nonfinite membrane enclosure.')
                    sl = (ul >= l.theta).astype(float); su = (uu >= l.theta).astype(float)
                    counts_lo += sl.astype(int); counts_hi += su.astype(int)
                return finish(model, counts_lo, counts_hi, target, guard)
            fl, fu, dl, du = independent_profiles(stream, epsilon, l.beta)
            fl, fu = linear(l.weight, np.zeros(H), fl, fu)
            bl = np.zeros(H); bu = bl.copy()
            for t in range(T):
                bl, bu = add(scale((bl, bu), l.beta), (l.bias, l.bias))
                fl[t], fu[t] = add((fl[t], fu[t]), (bl, bu))
            dl, du = linear(l.weight, l.bias, dl, du)
            lows = []; highs = []; work = 0
            for j in range(H):
                a, b, w, _ = _count_envelope(fl[:, j], fu[:, j], dl[:, j], du[:, j], l.beta, l.theta)
                lows.append(a); highs.append(b); work += w
            return finish(model, lows, highs, target, guard, count_states_processed=work)
    except FloatingPointError as error:
        return {'status': 'numerical_failure', 'reason': str(error), 'certified': False, 'exact_box_margin': None}
