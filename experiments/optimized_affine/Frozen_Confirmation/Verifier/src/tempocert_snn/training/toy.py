"""Disjoint temporal-order fixtures, with identical per-line event counts."""
import torch
from tempocert_snn.events import EventStream
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier


def toy_splits():
    # Every sample has one event on each line: labels cannot be read from counts.
    pairs = [(0,3), (1,4), (2,5), (0,4), (1,5), (0,5)]
    groups = []
    for a,b in pairs:
        groups.append([(EventStream.from_pairs(6,2,[(0,a),(1,b)]),0),
                       (EventStream.from_pairs(6,2,[(1,a),(0,b)]),1)])
    return {'train':sum(groups[:3],[]), 'validation':groups[3], 'test':sum(groups[4:],[])}


def make_model(seed=17):
    torch.manual_seed(seed)
    model = TorchSoftResetLIFClassifier(2,[4],2,[0.7],[1.0])
    with torch.no_grad():
        model.layers[0].weight.uniform_(-0.3,1.3)
        model.layers[0].bias.uniform_(-0.05,0.05)
        model.readout_weight.normal_(0,0.3)
    return model
