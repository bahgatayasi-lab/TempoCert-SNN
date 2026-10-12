"""Deterministic multi-layer soft-reset LIF classifier.

This is deliberately a small NumPy reference implementation.  The later
PyTorch training model must be checked against it on fixed toy inputs before
it is used to produce any certified result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


class ModelSpecificationError(ValueError):
    """Raised when a deterministic LIF model has inconsistent dimensions."""


@dataclass(frozen=True)
class LIFLayer:
    """One feed-forward LIF layer with a soft reset from the previous spike."""

    weight: NDArray[np.float64]
    bias: NDArray[np.float64]
    beta: float
    theta: float

    def __post_init__(self) -> None:
        weight = np.asarray(self.weight, dtype=np.float64)
        bias = np.asarray(self.bias, dtype=np.float64)
        if weight.ndim != 2:
            raise ModelSpecificationError("layer weight must have shape [out_features, in_features]")
        if bias.shape != (weight.shape[0],):
            raise ModelSpecificationError("layer bias must have shape [out_features]")
        if not (0.0 <= float(self.beta) <= 1.0):
            raise ModelSpecificationError("beta must lie in [0, 1]")
        if not np.isfinite(self.theta) or float(self.theta) <= 0.0:
            raise ModelSpecificationError("theta must be a finite positive number")
        if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
            raise ModelSpecificationError("weights and biases must be finite")
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "beta", float(self.beta))
        object.__setattr__(self, "theta", float(self.theta))

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])


@dataclass(frozen=True)
class SimulationResult:
    """Model outputs plus optional full recurrent traces for a single stream."""

    logits: NDArray[np.float64]
    predicted_class: int
    spike_counts: NDArray[np.float64]
    membranes: tuple[NDArray[np.float64], ...] | None = None
    spikes: tuple[NDArray[np.float64], ...] | None = None


@dataclass(frozen=True)
class SoftResetLIFClassifier:
    """A deterministic LIF stack with an accumulated-spike linear readout.

    At time ``t`` each layer applies

    ``u_t = beta*u_(t-1) + W*s_t^(previous layer) + b - theta*s_(t-1)``
    ``s_t = 1[u_t >= theta]``.

    The inclusive threshold convention and float64 simulation are part of the
    Phase 0 contract.  ``numpy.argmax`` supplies a lowest-index tie break, but
    a robustness certificate must use a *strictly positive* class margin.
    """

    layers: tuple[LIFLayer, ...]
    readout_weight: NDArray[np.float64]
    readout_bias: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not self.layers:
            raise ModelSpecificationError("at least one LIF layer is required")
        for previous, current in zip(self.layers, self.layers[1:], strict=False):
            if previous.out_features != current.in_features:
                raise ModelSpecificationError("adjacent LIF layer dimensions do not compose")

        readout_weight = np.asarray(self.readout_weight, dtype=np.float64)
        readout_bias = np.asarray(self.readout_bias, dtype=np.float64)
        if readout_weight.ndim != 2 or readout_weight.shape[1] != self.layers[-1].out_features:
            raise ModelSpecificationError(
                "readout_weight must have shape [n_classes, final_layer_features]"
            )
        if readout_bias.shape != (readout_weight.shape[0],):
            raise ModelSpecificationError("readout_bias must have shape [n_classes]")
        if readout_weight.shape[0] < 2:
            raise ModelSpecificationError("a classifier requires at least two classes")
        if not np.all(np.isfinite(readout_weight)) or not np.all(np.isfinite(readout_bias)):
            raise ModelSpecificationError("readout parameters must be finite")
        object.__setattr__(self, "readout_weight", readout_weight)
        object.__setattr__(self, "readout_bias", readout_bias)

    @property
    def input_features(self) -> int:
        return self.layers[0].in_features

    @property
    def n_classes(self) -> int:
        return int(self.readout_weight.shape[0])

    def simulate(self, dense_input: NDArray[np.float64], trace: bool = False) -> SimulationResult:
        """Simulate one ``[time, input_line]`` binary or real-valued input tensor."""

        x = np.asarray(dense_input, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_features:
            raise ModelSpecificationError(
                f"dense_input must have shape [time, {self.input_features}]"
            )
        if x.shape[0] <= 0:
            raise ModelSpecificationError("dense_input must contain at least one time step")
        if not np.all(np.isfinite(x)):
            raise ModelSpecificationError("dense_input must be finite")

        n_steps = x.shape[0]
        u_previous = [np.zeros(layer.out_features, dtype=np.float64) for layer in self.layers]
        s_previous = [np.zeros(layer.out_features, dtype=np.float64) for layer in self.layers]
        membrane_trace = [
            np.zeros((n_steps, layer.out_features), dtype=np.float64) for layer in self.layers
        ]
        spike_trace = [
            np.zeros((n_steps, layer.out_features), dtype=np.float64) for layer in self.layers
        ]

        for time_index in range(n_steps):
            current_input = x[time_index]
            for layer_index, layer in enumerate(self.layers):
                membrane = (
                    layer.beta * u_previous[layer_index]
                    + layer.weight @ current_input
                    + layer.bias
                    - layer.theta * s_previous[layer_index]
                )
                spike = (membrane >= layer.theta).astype(np.float64)
                membrane_trace[layer_index][time_index] = membrane
                spike_trace[layer_index][time_index] = spike
                u_previous[layer_index] = membrane
                s_previous[layer_index] = spike
                current_input = spike

        spike_counts = spike_trace[-1].sum(axis=0)
        logits = self.readout_weight @ spike_counts + self.readout_bias
        return SimulationResult(
            logits=logits,
            predicted_class=int(np.argmax(logits)),
            spike_counts=spike_counts,
            membranes=tuple(membrane_trace) if trace else None,
            spikes=tuple(spike_trace) if trace else None,
        )


def make_timing_sensitive_toy_model(class_one_bias: float = 0.5) -> SoftResetLIFClassifier:
    """Return a one-neuron model whose output can change under legal retiming.

    With source events at times 0 and 3 in a four-bin horizon and ``epsilon=1``,
    the clean sequence has zero output spikes while the legal relocation to
    times 1 and 2 has one.  Tests use this model to demonstrate that enumeration
    catches a timing counterexample.
    """

    layer = LIFLayer(
        weight=np.array([[0.8]], dtype=np.float64),
        bias=np.array([0.0], dtype=np.float64),
        beta=0.5,
        theta=1.0,
    )
    return SoftResetLIFClassifier(
        layers=(layer,),
        readout_weight=np.array([[1.0], [0.0]], dtype=np.float64),
        readout_bias=np.array([0.0, class_one_bias], dtype=np.float64),
    )
