"""PyTorch implementation of the frozen Phase 1A soft-reset LIF contract.

This module is intentionally separate from the NumPy reference implementation.
It uses the same delayed soft reset and inclusive threshold, but no surrogate
gradient or certified bound logic. It is a forward-model validation target,
not a certificate by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from tempocert_snn.models.lif import ModelSpecificationError, SoftResetLIFClassifier


@dataclass(frozen=True)
class TorchSimulationResult:
    """Logits and optional recurrent traces from one deterministic PyTorch run."""

    logits: torch.Tensor
    predicted_class: int
    spike_counts: torch.Tensor
    membranes: tuple[torch.Tensor, ...] | None = None
    spikes: tuple[torch.Tensor, ...] | None = None


class TorchLIFLayer(nn.Module):
    """A trainable linear map plus fixed delayed soft-reset dynamics."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        beta: float,
        theta: float,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(in_features, int) or in_features <= 0:
            raise ModelSpecificationError("in_features must be a positive integer")
        if not isinstance(out_features, int) or out_features <= 0:
            raise ModelSpecificationError("out_features must be a positive integer")
        if not 0.0 <= float(beta) <= 1.0:
            raise ModelSpecificationError("beta must lie in [0, 1]")
        if not float(theta) > 0.0:
            raise ModelSpecificationError("theta must be positive")

        self.weight = nn.Parameter(
            torch.zeros((out_features, in_features), dtype=dtype, device=device)
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
        self.register_buffer("beta", torch.tensor(float(beta), dtype=dtype, device=device))
        self.register_buffer("theta", torch.tensor(float(theta), dtype=dtype, device=device))

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])


class TorchSoftResetLIFClassifier(nn.Module):
    r"""A Phase 1A PyTorch forward model matching the NumPy reference semantics.

    The update is exactly

    \[
    u_t = beta*u_{t-1} + W*s_t^{previous} + b - theta*s_{t-1},
    \qquad s_t = 1[u_t >= theta].
    \]

    All Phase 1A equivalence tests use CPU float64. GPU acceleration and
    surrogate gradients are deliberately deferred until this deterministic
    contract is established.
    """

    def __init__(
        self,
        input_features: int,
        hidden_features: Sequence[int],
        n_classes: int,
        betas: Sequence[float],
        thetas: Sequence[float],
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(input_features, int) or input_features <= 0:
            raise ModelSpecificationError("input_features must be a positive integer")
        if not hidden_features:
            raise ModelSpecificationError("at least one LIF layer is required")
        if len(hidden_features) != len(betas) or len(hidden_features) != len(thetas):
            raise ModelSpecificationError("hidden_features, betas, and thetas must have equal length")
        if not isinstance(n_classes, int) or n_classes < 2:
            raise ModelSpecificationError("n_classes must be at least two")

        layers: list[TorchLIFLayer] = []
        previous_features = input_features
        for out_features, beta, theta in zip(hidden_features, betas, thetas, strict=True):
            layer = TorchLIFLayer(
                previous_features,
                int(out_features),
                float(beta),
                float(theta),
                dtype=dtype,
                device=device,
            )
            layers.append(layer)
            previous_features = int(out_features)

        self.layers = nn.ModuleList(layers)
        self.readout_weight = nn.Parameter(
            torch.zeros((n_classes, previous_features), dtype=dtype, device=device)
        )
        self.readout_bias = nn.Parameter(torch.zeros(n_classes, dtype=dtype, device=device))

    @property
    def input_features(self) -> int:
        return self.layers[0].in_features

    @property
    def n_classes(self) -> int:
        return int(self.readout_weight.shape[0])

    @property
    def state_dtype(self) -> torch.dtype:
        return self.readout_weight.dtype

    @classmethod
    def from_numpy(
        cls,
        reference: SoftResetLIFClassifier,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = "cpu",
    ) -> "TorchSoftResetLIFClassifier":
        """Copy a frozen NumPy reference model into an independent PyTorch model."""

        model = cls(
            input_features=reference.input_features,
            hidden_features=tuple(layer.out_features for layer in reference.layers),
            n_classes=reference.n_classes,
            betas=tuple(layer.beta for layer in reference.layers),
            thetas=tuple(layer.theta for layer in reference.layers),
            dtype=dtype,
            device=device,
        )
        with torch.no_grad():
            for torch_layer, numpy_layer in zip(model.layers, reference.layers, strict=True):
                torch_layer.weight.copy_(
                    torch.as_tensor(numpy_layer.weight, dtype=dtype, device=torch_layer.weight.device)
                )
                torch_layer.bias.copy_(
                    torch.as_tensor(numpy_layer.bias, dtype=dtype, device=torch_layer.bias.device)
                )
            model.readout_weight.copy_(
                torch.as_tensor(
                    reference.readout_weight,
                    dtype=dtype,
                    device=model.readout_weight.device,
                )
            )
            model.readout_bias.copy_(
                torch.as_tensor(
                    reference.readout_bias,
                    dtype=dtype,
                    device=model.readout_bias.device,
                )
            )
        return model

    def forward(self, dense_input: torch.Tensor) -> torch.Tensor:
        """Return only logits, following the standard PyTorch module convention."""

        return self.simulate(dense_input, trace=False).logits

    def simulate(self, dense_input: torch.Tensor, trace: bool = False) -> TorchSimulationResult:
        """Simulate one time-major input with shape [time, input_line]."""

        device = self.readout_weight.device
        x = torch.as_tensor(dense_input, dtype=self.state_dtype, device=device)
        if x.ndim != 2 or x.shape[1] != self.input_features:
            raise ModelSpecificationError(
                f"dense_input must have shape [time, {self.input_features}]"
            )
        if x.shape[0] <= 0:
            raise ModelSpecificationError("dense_input must contain at least one time step")
        if not bool(torch.isfinite(x).all().item()):
            raise ModelSpecificationError("dense_input must be finite")

        n_steps = int(x.shape[0])
        u_previous = [
            torch.zeros(layer.out_features, dtype=self.state_dtype, device=device)
            for layer in self.layers
        ]
        s_previous = [
            torch.zeros(layer.out_features, dtype=self.state_dtype, device=device)
            for layer in self.layers
        ]
        membrane_trace: list[list[torch.Tensor]] = [[] for _ in self.layers]
        spike_trace: list[list[torch.Tensor]] = [[] for _ in self.layers]
        spike_counts = torch.zeros(
            self.layers[-1].out_features, dtype=self.state_dtype, device=device
        )

        for time_index in range(n_steps):
            current_input = x[time_index]
            for layer_index, layer in enumerate(self.layers):
                membrane = (
                    layer.beta * u_previous[layer_index]
                    + current_input @ layer.weight.T
                    + layer.bias
                    - layer.theta * s_previous[layer_index]
                )
                spike = (membrane >= layer.theta).to(dtype=self.state_dtype)
                if trace:
                    membrane_trace[layer_index].append(membrane)
                    spike_trace[layer_index].append(spike)
                u_previous[layer_index] = membrane
                s_previous[layer_index] = spike
                current_input = spike
            spike_counts = spike_counts + current_input

        membranes = (
            tuple(torch.stack(layer_trace, dim=0) for layer_trace in membrane_trace)
            if trace
            else None
        )
        spikes = (
            tuple(torch.stack(layer_trace, dim=0) for layer_trace in spike_trace)
            if trace
            else None
        )
        logits = self.readout_weight @ spike_counts + self.readout_bias
        return TorchSimulationResult(
            logits=logits,
            predicted_class=int(torch.argmax(logits).item()),
            spike_counts=spike_counts,
            membranes=membranes,
            spikes=spikes,
        )
