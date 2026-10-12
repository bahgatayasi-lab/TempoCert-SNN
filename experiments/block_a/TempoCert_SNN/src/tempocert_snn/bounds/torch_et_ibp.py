"""PyTorch event-transport IBP and a differentiable certified-margin loss.

``torch_event_transport_ibp(..., threshold_relaxation="interval")`` is the
autograd-compatible PyTorch counterpart of the Phase 1B NumPy reference.  It
must agree with that reference before it is used for optimization.

``threshold_relaxation="parallel_linear"`` additionally replaces each
threshold-crossing Heaviside interval by a sound affine envelope.  This keeps
a differentiable path from the certified margin to trainable parameters.  It
is intentionally documented as a simple Phase 1C envelope, not as a claim of
full ET-CROWN tightness.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal

import torch
from torch import Tensor

from tempocert_snn.bounds.transport import (
    TransportOuterRelaxation,
    build_transport_outer_relaxation,
)
from tempocert_snn.events import EventStream
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier


ThresholdRelaxation = Literal["interval", "parallel_linear"]


class TorchIBPError(ValueError):
    """Raised when a Phase 1C PyTorch ET-IBP request is not meaningful."""


@dataclass(frozen=True)
class TorchAffineForm:
    """Vector-valued affine transport forms of shape ``[feature, event, time]``."""

    coefficients: Tensor
    bias: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.coefficients, Tensor) or not isinstance(self.bias, Tensor):
            raise TorchIBPError("affine coefficients and bias must be torch tensors")
        if self.coefficients.ndim != 3:
            raise TorchIBPError(
                "affine coefficients must have shape [features, n_events, horizon]"
            )
        if tuple(self.bias.shape) != (int(self.coefficients.shape[0]),):
            raise TorchIBPError("affine bias must have shape [features]")
        if self.coefficients.device != self.bias.device:
            raise TorchIBPError("affine coefficients and bias must share a device")
        if self.coefficients.dtype != self.bias.dtype:
            raise TorchIBPError("affine coefficients and bias must share a dtype")
        if not self.coefficients.is_floating_point() or not self.bias.is_floating_point():
            raise TorchIBPError("affine coefficients and bias must use floating-point tensors")
        if not bool(torch.isfinite(self.coefficients).all().detach().cpu().item()):
            raise TorchIBPError("affine coefficients must be finite")
        if not bool(torch.isfinite(self.bias).all().detach().cpu().item()):
            raise TorchIBPError("affine bias must be finite")

    @property
    def n_features(self) -> int:
        return int(self.coefficients.shape[0])

    @property
    def n_events(self) -> int:
        return int(self.coefficients.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.coefficients.shape[2])

    @classmethod
    def constant(cls, values: Tensor, n_events: int, horizon: int) -> "TorchAffineForm":
        """Create constant affine forms while preserving the tensor graph."""

        if not isinstance(values, Tensor) or values.ndim != 1:
            raise TorchIBPError("constant affine values must be a [features] tensor")
        if not isinstance(n_events, int) or n_events < 0:
            raise TorchIBPError("n_events must be a non-negative integer")
        if not isinstance(horizon, int) or horizon <= 0:
            raise TorchIBPError("horizon must be a positive integer")
        return cls(
            coefficients=values.new_zeros((values.numel(), n_events, horizon)),
            bias=values,
        )


@dataclass(frozen=True)
class TorchAffineBounds:
    """Affine lower and upper bounds for one vector-valued signal."""

    lower: TorchAffineForm
    upper: TorchAffineForm

    def __post_init__(self) -> None:
        if self.lower.coefficients.shape != self.upper.coefficients.shape:
            raise TorchIBPError("lower and upper affine forms must have identical shapes")


@dataclass(frozen=True)
class TorchIBPResult:
    """Tensor-valued Phase 1C certificate result for a single event stream.

    ``certified_margin`` and ``pairwise_lower_margins`` retain their autograd
    graph.  ``certified`` is a detached Boolean reporting whether the current
    model has a strict certificate under the selected relaxation.
    """

    method: str
    domain_name: str
    threshold_relaxation: ThresholdRelaxation
    target_class: int
    clean_logits: Tensor
    lower_logits: Tensor
    upper_logits: Tensor
    competitor_classes: tuple[int, ...]
    pairwise_lower_margins: Tensor
    certified_margin: Tensor
    certified: bool
    spike_count_lower: Tensor
    spike_count_upper: Tensor
    membrane_lower: tuple[Tensor, ...]
    membrane_upper: tuple[Tensor, ...]
    spike_lower: tuple[Tensor, ...]
    spike_upper: tuple[Tensor, ...]


def _validate_request(
    model: TorchSoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None,
    strict_margin_guard: float,
    threshold_relaxation: ThresholdRelaxation,
) -> tuple[int, Tensor, float]:
    if stream.n_lines != model.input_features:
        raise TorchIBPError(
            f"stream has {stream.n_lines} input lines, but model requires {model.input_features}"
        )
    if not isinstance(epsilon, int) or epsilon < 0:
        raise TorchIBPError("epsilon must be a non-negative integer")
    try:
        guard = float(strict_margin_guard)
    except (TypeError, ValueError) as error:
        raise TorchIBPError("strict_margin_guard must be a finite non-negative number") from error
    if not math.isfinite(guard) or guard < 0.0:
        raise TorchIBPError("strict_margin_guard must be a finite non-negative number")
    if threshold_relaxation not in ("interval", "parallel_linear"):
        raise TorchIBPError(
            "threshold_relaxation must be 'interval' or 'parallel_linear'"
        )

    device = model.readout_weight.device
    clean_input = torch.as_tensor(stream.to_dense(), dtype=model.state_dtype, device=device)
    with torch.no_grad():
        clean_logits = model.simulate(clean_input).logits
    selected_target = (
        int(torch.argmax(clean_logits).item()) if target_class is None else target_class
    )
    if not isinstance(selected_target, int) or not 0 <= selected_target < model.n_classes:
        raise TorchIBPError("target_class is outside the model class range")
    return selected_target, clean_logits, guard


def _constant(values: Tensor, domain: TransportOuterRelaxation) -> TorchAffineForm:
    return TorchAffineForm.constant(values, domain.n_events, domain.horizon)


def _scale_form(form: TorchAffineForm, scale: float | Tensor) -> TorchAffineForm:
    """Scale an affine form by a scalar or a separate scalar per feature."""

    if isinstance(scale, Tensor):
        if scale.ndim == 0:
            return TorchAffineForm(form.coefficients * scale, form.bias * scale)
        if tuple(scale.shape) == (form.n_features,):
            return TorchAffineForm(
                form.coefficients * scale[:, None, None], form.bias * scale
            )
        raise TorchIBPError("tensor affine scale must be scalar or have shape [features]")
    return TorchAffineForm(form.coefficients * float(scale), form.bias * float(scale))


def _add_scaled(*terms: tuple[float | Tensor, TorchAffineForm]) -> TorchAffineForm:
    """Add scalar-weighted affine forms while preserving autograd links."""

    if not terms:
        raise TorchIBPError("at least one affine term is required")
    prototype = terms[0][1]
    coefficients = prototype.coefficients.new_zeros(prototype.coefficients.shape)
    bias = prototype.bias.new_zeros(prototype.bias.shape)
    for scale, form in terms:
        if form.coefficients.shape != prototype.coefficients.shape:
            raise TorchIBPError("cannot add affine forms with different shapes")
        scaled = _scale_form(form, scale)
        coefficients = coefficients + scaled.coefficients
        bias = bias + scaled.bias
    return TorchAffineForm(coefficients, bias)


def _add_bias(form: TorchAffineForm, offset: Tensor) -> TorchAffineForm:
    if tuple(offset.shape) != (form.n_features,):
        raise TorchIBPError("affine offset must have shape [features]")
    return TorchAffineForm(form.coefficients, form.bias + offset)


def _domain_mask(domain: TransportOuterRelaxation, reference: Tensor) -> Tensor:
    return torch.as_tensor(domain.candidate_mask, dtype=torch.bool, device=reference.device)


def minimize_affine_transport(
    form: TorchAffineForm, domain: TransportOuterRelaxation
) -> Tensor:
    """Exactly minimize an affine form over the product of event simplexes."""

    if (form.n_events, form.horizon) != domain.candidate_mask.shape:
        raise TorchIBPError("affine transport shape does not match the domain")
    mask = _domain_mask(domain, form.coefficients)
    masked = form.coefficients.masked_fill(~mask.unsqueeze(0), float("inf"))
    return form.bias + torch.amin(masked, dim=-1).sum(dim=-1)


def maximize_affine_transport(
    form: TorchAffineForm, domain: TransportOuterRelaxation
) -> Tensor:
    """Exactly maximize an affine form over the product of event simplexes."""

    if (form.n_events, form.horizon) != domain.candidate_mask.shape:
        raise TorchIBPError("affine transport shape does not match the domain")
    mask = _domain_mask(domain, form.coefficients)
    masked = form.coefficients.masked_fill(~mask.unsqueeze(0), float("-inf"))
    return form.bias + torch.amax(masked, dim=-1).sum(dim=-1)


def _input_form_at_time(
    stream: EventStream,
    domain: TransportOuterRelaxation,
    time_index: int,
    reference: Tensor,
) -> TorchAffineForm:
    """Return the exact event-linked transport affine input at one time bin."""

    coefficients = reference.new_zeros((stream.n_lines, domain.n_events, domain.horizon))
    for event_index, line in enumerate(domain.source_lines):
        if domain.candidate_mask[event_index, time_index]:
            coefficients[line, event_index, time_index] = 1.0
    return TorchAffineForm(
        coefficients=coefficients,
        bias=reference.new_zeros((stream.n_lines,)),
    )


def _linear_affine_bounds(
    weight: Tensor, bias: Tensor, bounds: TorchAffineBounds
) -> TorchAffineBounds:
    """Propagate affine bounds through a trainable arbitrary-sign linear map."""

    if weight.ndim != 2 or int(weight.shape[1]) != bounds.lower.n_features:
        raise TorchIBPError("linear map does not compose with affine-bound features")
    if tuple(bias.shape) != (int(weight.shape[0]),):
        raise TorchIBPError("linear bias has incompatible shape")
    positive = torch.clamp_min(weight, 0.0)
    negative = torch.clamp_max(weight, 0.0)
    lower_coefficients = torch.einsum(
        "oi,ied->oed", positive, bounds.lower.coefficients
    ) + torch.einsum("oi,ied->oed", negative, bounds.upper.coefficients)
    upper_coefficients = torch.einsum(
        "oi,ied->oed", positive, bounds.upper.coefficients
    ) + torch.einsum("oi,ied->oed", negative, bounds.lower.coefficients)
    lower_bias = positive @ bounds.lower.bias + negative @ bounds.upper.bias + bias
    upper_bias = positive @ bounds.upper.bias + negative @ bounds.lower.bias + bias
    return TorchAffineBounds(
        lower=TorchAffineForm(lower_coefficients, lower_bias),
        upper=TorchAffineForm(upper_coefficients, upper_bias),
    )


def _threshold_affine_bounds(
    membrane: TorchAffineBounds,
    theta: Tensor,
    domain: TransportOuterRelaxation,
    threshold_relaxation: ThresholdRelaxation,
) -> tuple[TorchAffineBounds, Tensor, Tensor, Tensor, Tensor]:
    """Bound an inclusive Heaviside threshold and return scalar trace endpoints.

    In ``interval`` mode, this exactly matches Phase 1B: stable units are
    fixed and every threshold-crossing unit is relaxed to ``[0, 1]``.  In
    ``parallel_linear`` mode, a crossing unit receives the valid affine pair
    ``alpha * (L(u)-theta)`` and ``1 + alpha * (U(u)-theta)``.
    """

    lower_values = minimize_affine_transport(membrane.lower, domain)
    upper_values = maximize_affine_transport(membrane.upper, domain)
    always_off = upper_values < theta
    always_on = lower_values >= theta
    zeros = torch.zeros_like(lower_values)
    ones = torch.ones_like(lower_values)

    if threshold_relaxation == "interval":
        lower_spike_values = torch.where(always_on, ones, zeros)
        upper_spike_values = torch.where(always_off, zeros, ones)
        spike_bounds = TorchAffineBounds(
            lower=_constant(lower_spike_values, domain),
            upper=_constant(upper_spike_values, domain),
        )
        return (
            spike_bounds,
            lower_values,
            upper_values,
            lower_spike_values,
            upper_spike_values,
        )

    unstable = ~(always_off | always_on)
    # For an unstable unit, lower_values < theta <= upper_values.  The clamp
    # merely protects floating-point edge cases; it can only reduce alpha and
    # therefore preserves validity of the envelope.
    span = upper_values - lower_values
    machine_floor = torch.finfo(span.dtype).eps
    alpha = torch.reciprocal(torch.clamp_min(span, machine_floor))
    lower_relaxed = _add_bias(
        _scale_form(membrane.lower, alpha), -alpha * theta
    )
    upper_relaxed = _add_bias(
        _scale_form(membrane.upper, alpha), ones - alpha * theta
    )
    unstable_3d = unstable[:, None, None]
    lower_coefficients = torch.where(
        unstable_3d, lower_relaxed.coefficients, torch.zeros_like(lower_relaxed.coefficients)
    )
    upper_coefficients = torch.where(
        unstable_3d, upper_relaxed.coefficients, torch.zeros_like(upper_relaxed.coefficients)
    )
    lower_bias = torch.where(
        always_on,
        ones,
        torch.where(unstable, lower_relaxed.bias, zeros),
    )
    upper_bias = torch.where(
        always_off,
        zeros,
        torch.where(unstable, upper_relaxed.bias, ones),
    )
    spike_bounds = TorchAffineBounds(
        lower=TorchAffineForm(lower_coefficients, lower_bias),
        upper=TorchAffineForm(upper_coefficients, upper_bias),
    )
    return (
        spike_bounds,
        lower_values,
        upper_values,
        minimize_affine_transport(spike_bounds.lower, domain),
        maximize_affine_transport(spike_bounds.upper, domain),
    )


def _result_from_affine_outputs(
    *,
    target_class: int,
    clean_logits: Tensor,
    output_bounds: TorchAffineBounds,
    spike_count_bounds: TorchAffineBounds,
    domain: TransportOuterRelaxation,
    threshold_relaxation: ThresholdRelaxation,
    strict_margin_guard: float,
    membrane_lower: tuple[Tensor, ...],
    membrane_upper: tuple[Tensor, ...],
    spike_lower: tuple[Tensor, ...],
    spike_upper: tuple[Tensor, ...],
) -> TorchIBPResult:
    lower_logits = minimize_affine_transport(output_bounds.lower, domain)
    upper_logits = maximize_affine_transport(output_bounds.upper, domain)
    competitors = tuple(index for index in range(clean_logits.numel()) if index != target_class)
    pairwise_lower_margins: list[Tensor] = []
    for competitor in competitors:
        pairwise_form = TorchAffineForm(
            coefficients=(
                output_bounds.lower.coefficients[target_class]
                - output_bounds.upper.coefficients[competitor]
            ).unsqueeze(0),
            bias=(
                output_bounds.lower.bias[target_class]
                - output_bounds.upper.bias[competitor]
            ).reshape(1),
        )
        pairwise_lower_margins.append(minimize_affine_transport(pairwise_form, domain)[0])
    pairwise_tensor = torch.stack(pairwise_lower_margins)
    certified_margin = torch.amin(pairwise_tensor)
    certified = bool((certified_margin.detach() > strict_margin_guard).cpu().item())
    return TorchIBPResult(
        method="torch_event_transport_ibp",
        domain_name="capacity-dropped product of per-event transport simplexes",
        threshold_relaxation=threshold_relaxation,
        target_class=target_class,
        clean_logits=clean_logits,
        lower_logits=lower_logits,
        upper_logits=upper_logits,
        competitor_classes=competitors,
        pairwise_lower_margins=pairwise_tensor,
        certified_margin=certified_margin,
        certified=certified,
        spike_count_lower=minimize_affine_transport(spike_count_bounds.lower, domain),
        spike_count_upper=maximize_affine_transport(spike_count_bounds.upper, domain),
        membrane_lower=membrane_lower,
        membrane_upper=membrane_upper,
        spike_lower=spike_lower,
        spike_upper=spike_upper,
    )


def torch_event_transport_ibp(
    model: TorchSoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None = None,
    *,
    threshold_relaxation: ThresholdRelaxation = "interval",
    strict_margin_guard: float = 1e-12,
    candidate_mask=None,
) -> TorchIBPResult:
    """Compute a differentiable event-transport lower margin for one stream.

    With ``candidate_mask``, the result certifies ONLY the restricted
    subdomain, NOT the original full threat set. To certify the full set use
    a covering partition and take the minimum of all leaf bounds. The source
    clean logits may lie outside a restricted domain; they only fix the target.

    ``interval`` exactly mirrors the Phase 1B threshold rule and is the
    mandatory NumPy-parity mode.  ``parallel_linear`` is a sound, looser
    affine threshold envelope whose tensor-valued margin can be optimized with
    ``certified_margin_loss``.  Both modes use the same capacity-dropped
    product-simplex outer relaxation and therefore certify every legal
    capacity-one retiming when their margin is strictly positive.
    """

    # Phase 1F: restricted supports certify ONLY that subdomain. Default unchanged.
    selected_target, clean_logits, guard = _validate_request(
        model,
        stream,
        epsilon,
        target_class,
        strict_margin_guard,
        threshold_relaxation,
    )
    domain = build_transport_outer_relaxation(stream, epsilon)
    if candidate_mask is not None:
        import numpy as np
        mask = np.asarray(candidate_mask)
        if mask.dtype != np.bool_ or mask.shape != domain.candidate_mask.shape:
            raise TorchIBPError("candidate_mask must be Boolean and match [events, horizon]")
        if np.any(mask & ~domain.candidate_mask) or np.any(~mask.any(axis=1)):
            raise TorchIBPError("candidate_mask must be a nonempty subset per event")
        domain = replace(domain, candidate_mask=mask.copy())
    reference = model.readout_weight
    zero_bounds_by_layer = tuple(
        TorchAffineBounds(
            lower=_constant(reference.new_zeros((layer.out_features,)), domain),
            upper=_constant(reference.new_zeros((layer.out_features,)), domain),
        )
        for layer in model.layers
    )
    previous_membrane = list(zero_bounds_by_layer)
    previous_spike = list(zero_bounds_by_layer)
    membrane_lower_records: list[list[Tensor]] = [[] for _ in model.layers]
    membrane_upper_records: list[list[Tensor]] = [[] for _ in model.layers]
    spike_lower_records: list[list[Tensor]] = [[] for _ in model.layers]
    spike_upper_records: list[list[Tensor]] = [[] for _ in model.layers]
    spike_count_lower = _constant(
        reference.new_zeros((model.layers[-1].out_features,)), domain
    )
    spike_count_upper = _constant(
        reference.new_zeros((model.layers[-1].out_features,)), domain
    )

    for time_index in range(stream.horizon):
        current_bounds = TorchAffineBounds(
            lower=_input_form_at_time(stream, domain, time_index, reference),
            upper=_input_form_at_time(stream, domain, time_index, reference),
        )
        for layer_index, layer in enumerate(model.layers):
            drive_bounds = _linear_affine_bounds(layer.weight, layer.bias, current_bounds)
            membrane_bounds = TorchAffineBounds(
                lower=_add_scaled(
                    (layer.beta, previous_membrane[layer_index].lower),
                    (1.0, drive_bounds.lower),
                    (-layer.theta, previous_spike[layer_index].upper),
                ),
                upper=_add_scaled(
                    (layer.beta, previous_membrane[layer_index].upper),
                    (1.0, drive_bounds.upper),
                    (-layer.theta, previous_spike[layer_index].lower),
                ),
            )
            (
                spike_bounds,
                lower_values,
                upper_values,
                lower_spike_values,
                upper_spike_values,
            ) = _threshold_affine_bounds(
                membrane_bounds,
                layer.theta,
                domain,
                threshold_relaxation,
            )
            membrane_lower_records[layer_index].append(lower_values)
            membrane_upper_records[layer_index].append(upper_values)
            spike_lower_records[layer_index].append(lower_spike_values)
            spike_upper_records[layer_index].append(upper_spike_values)
            previous_membrane[layer_index] = membrane_bounds
            previous_spike[layer_index] = spike_bounds
            current_bounds = spike_bounds
            if layer_index == len(model.layers) - 1:
                spike_count_lower = _add_scaled(
                    (1.0, spike_count_lower), (1.0, spike_bounds.lower)
                )
                spike_count_upper = _add_scaled(
                    (1.0, spike_count_upper), (1.0, spike_bounds.upper)
                )

    output_bounds = _linear_affine_bounds(
        model.readout_weight,
        model.readout_bias,
        TorchAffineBounds(lower=spike_count_lower, upper=spike_count_upper),
    )
    result = _result_from_affine_outputs(
        target_class=selected_target,
        clean_logits=clean_logits,
        output_bounds=output_bounds,
        spike_count_bounds=TorchAffineBounds(
            lower=spike_count_lower, upper=spike_count_upper
        ),
        domain=domain,
        threshold_relaxation=threshold_relaxation,
        strict_margin_guard=guard,
        membrane_lower=tuple(torch.stack(values, dim=0) for values in membrane_lower_records),
        membrane_upper=tuple(torch.stack(values, dim=0) for values in membrane_upper_records),
        spike_lower=tuple(torch.stack(values, dim=0) for values in spike_lower_records),
        spike_upper=tuple(torch.stack(values, dim=0) for values in spike_upper_records),
    )

    if candidate_mask is not None:
        result = replace(result, domain_name="restricted event-support subdomain ONLY")
    return result


def certified_margin_loss(result: TorchIBPResult, margin_target: float = 0.0) -> Tensor:
    """Return a smooth upper bound on target-margin violations.

    The loss is ``log(1 + sum_k exp(margin_target - lower_margin[y, k]))``.
    Minimizing it pushes every certified pairwise lower margin above
    ``margin_target``.  It is useful for a single stream; batching and data
    pipelines are intentionally a later phase.
    """

    try:
        target = float(margin_target)
    except (TypeError, ValueError) as error:
        raise TorchIBPError("margin_target must be finite") from error
    if not math.isfinite(target):
        raise TorchIBPError("margin_target must be finite")
    zero = result.pairwise_lower_margins.new_zeros((1,))
    violations = target - result.pairwise_lower_margins
    return torch.logsumexp(torch.cat((zero, violations), dim=0), dim=0)


__all__ = [
    "ThresholdRelaxation",
    "TorchAffineBounds",
    "TorchAffineForm",
    "TorchIBPError",
    "TorchIBPResult",
    "certified_margin_loss",
    "maximize_affine_transport",
    "minimize_affine_transport",
    "torch_event_transport_ibp",
]
