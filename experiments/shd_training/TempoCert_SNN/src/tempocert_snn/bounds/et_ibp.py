"""Sound reference bounds for event-linked spike-retiming transport.

This module implements the first scalable *bounding* component of
TempoCert-SNN.  It deliberately keeps the verifier-facing mathematics small
and inspectable:

* ``event_transport_ibp`` tracks affine lower and upper forms over a product
  of per-event transport simplexes.  It preserves the fact that one source
  event selects exactly one time destination, but it drops destination
  capacity and permits fractional splitting.  The result is therefore a
  sound outer bound for every legal capacity-one retiming, not an exact model
  of the legal schedule set.
* ``independent_bin_ibp`` is a conventional bin-wise interval baseline.  It
  drops both the one-destination coupling and destination capacity.

The threshold nonlinearity is bounded with the elementary interval envelope:
an always-off/on neuron is fixed exactly; otherwise its spike is relaxed to
``[0, 1]``.  This is intentionally a reference ET-IBP implementation rather
than the future differentiable ET-CROWN / certified-training engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tempocert_snn.bounds.transport import (
    TransportOuterRelaxation,
    build_transport_outer_relaxation,
)
from tempocert_snn.events import EventStream
from tempocert_snn.models.lif import SoftResetLIFClassifier


FloatArray = NDArray[np.float64]


class IBPError(ValueError):
    """Raised when an ET-IBP request is outside the Phase 1B contract."""


@dataclass(frozen=True)
class AffineForm:
    """A vector of affine functions of event transport variables.

    A form with ``F`` features, ``M`` source events, and horizon ``T`` means

    ``bias[f] + sum_{e,t} coefficients[f, e, t] * p[e, t]``.

    The caller supplies the transport domain that restricts each ``p[e]`` to
    its supported simplex.  Keeping the form independent of a particular
    domain makes the linear LIF propagation explicit and easy to audit.
    """

    coefficients: FloatArray
    bias: FloatArray

    def __post_init__(self) -> None:
        coefficients = np.asarray(self.coefficients, dtype=np.float64)
        bias = np.asarray(self.bias, dtype=np.float64)
        if coefficients.ndim != 3:
            raise IBPError("affine coefficients must have shape [features, n_events, horizon]")
        if bias.shape != (coefficients.shape[0],):
            raise IBPError("affine bias must have shape [features]")
        if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(bias)):
            raise IBPError("affine coefficients and bias must be finite")
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "bias", bias)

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
    def constant(
        cls, values: FloatArray, n_events: int, horizon: int
    ) -> "AffineForm":
        """Build constant affine forms with the specified transport shape."""

        constants = np.asarray(values, dtype=np.float64)
        if constants.ndim != 1:
            raise IBPError("constant affine values must have shape [features]")
        if not isinstance(n_events, int) or n_events < 0:
            raise IBPError("n_events must be a non-negative integer")
        if not isinstance(horizon, int) or horizon <= 0:
            raise IBPError("horizon must be a positive integer")
        return cls(
            coefficients=np.zeros((constants.size, n_events, horizon), dtype=np.float64),
            bias=constants,
        )


@dataclass(frozen=True)
class AffineBounds:
    """Affine lower and upper bounds for one vector-valued signal."""

    lower: AffineForm
    upper: AffineForm

    def __post_init__(self) -> None:
        if self.lower.coefficients.shape != self.upper.coefficients.shape:
            raise IBPError("lower and upper affine bounds must have the same shape")


@dataclass(frozen=True)
class IBPResult:
    """Certificate-relevant output of one Phase 1B bound computation.

    ``certified_margin`` is a sound lower bound on the target-versus-all-other
    logit margin.  A positive value greater than ``strict_margin_guard`` is a
    certificate for every *legal* capacity-one retiming because that schedule
    set is contained in the relaxation used by this implementation.
    """

    method: str
    domain_name: str
    target_class: int
    clean_logits: FloatArray
    lower_logits: FloatArray
    upper_logits: FloatArray
    competitor_classes: tuple[int, ...]
    pairwise_lower_margins: FloatArray
    certified_margin: float
    certified: bool
    spike_count_lower: FloatArray
    spike_count_upper: FloatArray
    membrane_lower: tuple[FloatArray, ...]
    membrane_upper: tuple[FloatArray, ...]
    spike_lower: tuple[FloatArray, ...]
    spike_upper: tuple[FloatArray, ...]


def _validate_request(
    model: SoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None,
    strict_margin_guard: float,
) -> tuple[int, FloatArray]:
    if stream.n_lines != model.input_features:
        raise IBPError(
            f"stream has {stream.n_lines} input lines, but model requires {model.input_features}"
        )
    if not isinstance(epsilon, int) or epsilon < 0:
        raise IBPError("epsilon must be a non-negative integer")
    if not np.isfinite(strict_margin_guard) or strict_margin_guard < 0.0:
        raise IBPError("strict_margin_guard must be a finite non-negative number")

    clean_logits = model.simulate(stream.to_dense()).logits
    selected_target = int(np.argmax(clean_logits)) if target_class is None else target_class
    if not isinstance(selected_target, int) or not 0 <= selected_target < model.n_classes:
        raise IBPError("target_class is outside the model class range")
    return selected_target, clean_logits


def _constant(values: FloatArray, domain: TransportOuterRelaxation) -> AffineForm:
    return AffineForm.constant(values, domain.n_events, domain.horizon)


def _add_scaled(*terms: tuple[float, AffineForm]) -> AffineForm:
    """Return the sum of scalar-weighted forms after strict shape checking."""

    if not terms:
        raise IBPError("at least one affine term is required")
    first = terms[0][1]
    expected_shape = first.coefficients.shape
    coefficients = np.zeros(expected_shape, dtype=np.float64)
    bias = np.zeros(first.bias.shape, dtype=np.float64)
    for scale, form in terms:
        if form.coefficients.shape != expected_shape:
            raise IBPError("cannot add affine forms with different shapes")
        coefficients += float(scale) * form.coefficients
        bias += float(scale) * form.bias
    return AffineForm(coefficients=coefficients, bias=bias)


def _input_form_at_time(
    stream: EventStream, domain: TransportOuterRelaxation, time_index: int
) -> AffineForm:
    """Return the exact transport-affine raster value at one time bin."""

    coefficients = np.zeros(
        (stream.n_lines, domain.n_events, domain.horizon), dtype=np.float64
    )
    for event_index, line in enumerate(domain.source_lines):
        if domain.candidate_mask[event_index, time_index]:
            coefficients[line, event_index, time_index] = 1.0
    return AffineForm(coefficients=coefficients, bias=np.zeros(stream.n_lines, dtype=np.float64))


def _linear_affine_bounds(
    weight: FloatArray, bias: FloatArray, bounds: AffineBounds
) -> AffineBounds:
    """Propagate lower/upper affine bounds through an arbitrary-sign linear map."""

    matrix = np.asarray(weight, dtype=np.float64)
    offset = np.asarray(bias, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != bounds.lower.n_features:
        raise IBPError("linear map does not compose with affine bound features")
    if offset.shape != (matrix.shape[0],):
        raise IBPError("linear bias has incompatible shape")

    positive = np.maximum(matrix, 0.0)
    negative = np.minimum(matrix, 0.0)
    lower_coefficients = np.einsum(
        "oi,ied->oed", positive, bounds.lower.coefficients, optimize=True
    ) + np.einsum("oi,ied->oed", negative, bounds.upper.coefficients, optimize=True)
    upper_coefficients = np.einsum(
        "oi,ied->oed", positive, bounds.upper.coefficients, optimize=True
    ) + np.einsum("oi,ied->oed", negative, bounds.lower.coefficients, optimize=True)
    lower_bias = positive @ bounds.lower.bias + negative @ bounds.upper.bias + offset
    upper_bias = positive @ bounds.upper.bias + negative @ bounds.lower.bias + offset
    return AffineBounds(
        lower=AffineForm(lower_coefficients, lower_bias),
        upper=AffineForm(upper_coefficients, upper_bias),
    )


def _threshold_affine_bounds(
    membrane: AffineBounds, layer_theta: float, domain: TransportOuterRelaxation
) -> tuple[AffineBounds, FloatArray, FloatArray]:
    """Apply the exact-or-``[0,1]`` Heaviside interval envelope.

    The scalar endpoints are evaluated exactly over the product simplex for
    the incoming affine bounds.  Only neurons with a threshold-crossing
    interval lose their transport dependence.
    """

    lower_values = domain.minimize_affine(membrane.lower.coefficients, membrane.lower.bias)
    upper_values = domain.maximize_affine(membrane.upper.coefficients, membrane.upper.bias)
    always_off = upper_values < layer_theta
    always_on = lower_values >= layer_theta
    lower_spike = np.where(always_on, 1.0, 0.0)
    upper_spike = np.where(always_off, 0.0, 1.0)
    return (
        AffineBounds(
            lower=_constant(lower_spike, domain),
            upper=_constant(upper_spike, domain),
        ),
        lower_values,
        upper_values,
    )


def _result_from_affine_outputs(
    *,
    method: str,
    domain_name: str,
    target_class: int,
    clean_logits: FloatArray,
    output_bounds: AffineBounds,
    domain: TransportOuterRelaxation,
    strict_margin_guard: float,
    spike_count_bounds: AffineBounds,
    membrane_lower: tuple[FloatArray, ...],
    membrane_upper: tuple[FloatArray, ...],
    spike_lower: tuple[FloatArray, ...],
    spike_upper: tuple[FloatArray, ...],
) -> IBPResult:
    lower_logits = domain.minimize_affine(
        output_bounds.lower.coefficients, output_bounds.lower.bias
    )
    upper_logits = domain.maximize_affine(
        output_bounds.upper.coefficients, output_bounds.upper.bias
    )
    competitors = tuple(index for index in range(clean_logits.size) if index != target_class)
    pairwise_lower_margins = np.empty(len(competitors), dtype=np.float64)
    for result_index, competitor in enumerate(competitors):
        margin_coefficients = (
            output_bounds.lower.coefficients[target_class]
            - output_bounds.upper.coefficients[competitor]
        )
        margin_bias = np.array(
            [
                output_bounds.lower.bias[target_class]
                - output_bounds.upper.bias[competitor]
            ],
            dtype=np.float64,
        )
        pairwise_lower_margins[result_index] = domain.minimize_affine(
            margin_coefficients[np.newaxis, :, :], margin_bias
        )[0]
    certified_margin = float(np.min(pairwise_lower_margins))
    return IBPResult(
        method=method,
        domain_name=domain_name,
        target_class=target_class,
        clean_logits=np.asarray(clean_logits, dtype=np.float64),
        lower_logits=lower_logits,
        upper_logits=upper_logits,
        competitor_classes=competitors,
        pairwise_lower_margins=pairwise_lower_margins,
        certified_margin=certified_margin,
        certified=bool(certified_margin > strict_margin_guard),
        spike_count_lower=domain.minimize_affine(
            spike_count_bounds.lower.coefficients, spike_count_bounds.lower.bias
        ),
        spike_count_upper=domain.maximize_affine(
            spike_count_bounds.upper.coefficients, spike_count_bounds.upper.bias
        ),
        membrane_lower=membrane_lower,
        membrane_upper=membrane_upper,
        spike_lower=spike_lower,
        spike_upper=spike_upper,
    )


def event_transport_ibp(
    model: SoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None = None,
    strict_margin_guard: float = 1e-12,
) -> IBPResult:
    """Bound a soft-reset LIF classifier over the event-transport outer domain.

    The product-simplex domain preserves the identity and one-destination
    constraint of each source event.  It intentionally drops the final-bin
    capacity constraint, so a positive result is sound for legal schedules but
    may be conservative.  This function is deterministic NumPy/float64 code
    intended to be compared with ``exhaustive_verify`` on tiny streams.
    """

    selected_target, clean_logits = _validate_request(
        model, stream, epsilon, target_class, strict_margin_guard
    )
    domain = build_transport_outer_relaxation(stream, epsilon)
    zero_bounds_by_layer = tuple(
        AffineBounds(
            lower=_constant(np.zeros(layer.out_features, dtype=np.float64), domain),
            upper=_constant(np.zeros(layer.out_features, dtype=np.float64), domain),
        )
        for layer in model.layers
    )
    previous_membrane = list(zero_bounds_by_layer)
    previous_spike = list(zero_bounds_by_layer)
    membrane_lower = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    membrane_upper = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    spike_lower = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    spike_upper = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    spike_count_lower = _constant(
        np.zeros(model.layers[-1].out_features, dtype=np.float64), domain
    )
    spike_count_upper = _constant(
        np.zeros(model.layers[-1].out_features, dtype=np.float64), domain
    )

    for time_index in range(stream.horizon):
        current_bounds = AffineBounds(
            lower=_input_form_at_time(stream, domain, time_index),
            upper=_input_form_at_time(stream, domain, time_index),
        )
        for layer_index, layer in enumerate(model.layers):
            drive_bounds = _linear_affine_bounds(layer.weight, layer.bias, current_bounds)
            membrane_bounds = AffineBounds(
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
            spike_bounds, lower_values, upper_values = _threshold_affine_bounds(
                membrane_bounds, layer.theta, domain
            )
            membrane_lower[layer_index][time_index] = lower_values
            membrane_upper[layer_index][time_index] = upper_values
            spike_lower[layer_index][time_index] = spike_bounds.lower.bias
            spike_upper[layer_index][time_index] = spike_bounds.upper.bias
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
        AffineBounds(lower=spike_count_lower, upper=spike_count_upper),
    )
    return _result_from_affine_outputs(
        method="event_transport_ibp_product_simplex",
        domain_name="capacity-dropped product of per-event transport simplexes",
        target_class=selected_target,
        clean_logits=clean_logits,
        output_bounds=output_bounds,
        domain=domain,
        strict_margin_guard=strict_margin_guard,
        spike_count_bounds=AffineBounds(
            lower=spike_count_lower, upper=spike_count_upper
        ),
        membrane_lower=tuple(membrane_lower),
        membrane_upper=tuple(membrane_upper),
        spike_lower=tuple(spike_lower),
        spike_upper=tuple(spike_upper),
    )


def _independent_input_box(
    stream: EventStream, domain: TransportOuterRelaxation
) -> tuple[FloatArray, FloatArray]:
    """Build a sound bin-wise box containing all legal retimed rasters.

    The lower endpoint records only forced singleton destinations.  The upper
    endpoint is one whenever at least one source event may occupy the cell.
    This deliberately does not encode count, event identity, or capacity
    coupling between bins.
    """

    lower = np.zeros((stream.horizon, stream.n_lines), dtype=np.float64)
    upper = np.zeros((stream.horizon, stream.n_lines), dtype=np.float64)
    for event_index, line in enumerate(domain.source_lines):
        candidates = np.flatnonzero(domain.candidate_mask[event_index])
        upper[candidates, line] = 1.0
        if candidates.size == 1:
            lower[candidates[0], line] = 1.0
    return lower, upper


def _linear_interval(
    weight: FloatArray, bias: FloatArray, lower: FloatArray, upper: FloatArray
) -> tuple[FloatArray, FloatArray]:
    matrix = np.asarray(weight, dtype=np.float64)
    offset = np.asarray(bias, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != lower.size or lower.shape != upper.shape:
        raise IBPError("linear interval map does not compose with its input bounds")
    positive = np.maximum(matrix, 0.0)
    negative = np.minimum(matrix, 0.0)
    return positive @ lower + negative @ upper + offset, positive @ upper + negative @ lower + offset


def independent_bin_ibp(
    model: SoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None = None,
    strict_margin_guard: float = 1e-12,
) -> IBPResult:
    """Run the conventional independent-bin interval baseline.

    This baseline contains every legal retiming but has no event-identity or
    one-destination coupling.  It exists to measure the contribution of the
    event-linked transport representation in ``event_transport_ibp``.
    """

    selected_target, clean_logits = _validate_request(
        model, stream, epsilon, target_class, strict_margin_guard
    )
    domain = build_transport_outer_relaxation(stream, epsilon)
    input_lower, input_upper = _independent_input_box(stream, domain)
    previous_membrane_lower = [
        np.zeros(layer.out_features, dtype=np.float64) for layer in model.layers
    ]
    previous_membrane_upper = [
        np.zeros(layer.out_features, dtype=np.float64) for layer in model.layers
    ]
    previous_spike_lower = [
        np.zeros(layer.out_features, dtype=np.float64) for layer in model.layers
    ]
    previous_spike_upper = [
        np.zeros(layer.out_features, dtype=np.float64) for layer in model.layers
    ]
    membrane_lower = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    membrane_upper = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    spike_lower = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    spike_upper = [
        np.zeros((stream.horizon, layer.out_features), dtype=np.float64) for layer in model.layers
    ]
    count_lower = np.zeros(model.layers[-1].out_features, dtype=np.float64)
    count_upper = np.zeros(model.layers[-1].out_features, dtype=np.float64)

    for time_index in range(stream.horizon):
        current_lower = input_lower[time_index]
        current_upper = input_upper[time_index]
        for layer_index, layer in enumerate(model.layers):
            drive_lower, drive_upper = _linear_interval(
                layer.weight, layer.bias, current_lower, current_upper
            )
            current_membrane_lower = (
                layer.beta * previous_membrane_lower[layer_index]
                + drive_lower
                - layer.theta * previous_spike_upper[layer_index]
            )
            current_membrane_upper = (
                layer.beta * previous_membrane_upper[layer_index]
                + drive_upper
                - layer.theta * previous_spike_lower[layer_index]
            )
            current_spike_lower = np.where(
                current_membrane_lower >= layer.theta, 1.0, 0.0
            )
            current_spike_upper = np.where(
                current_membrane_upper < layer.theta, 0.0, 1.0
            )
            membrane_lower[layer_index][time_index] = current_membrane_lower
            membrane_upper[layer_index][time_index] = current_membrane_upper
            spike_lower[layer_index][time_index] = current_spike_lower
            spike_upper[layer_index][time_index] = current_spike_upper
            previous_membrane_lower[layer_index] = current_membrane_lower
            previous_membrane_upper[layer_index] = current_membrane_upper
            previous_spike_lower[layer_index] = current_spike_lower
            previous_spike_upper[layer_index] = current_spike_upper
            current_lower = current_spike_lower
            current_upper = current_spike_upper
            if layer_index == len(model.layers) - 1:
                count_lower += current_spike_lower
                count_upper += current_spike_upper

    lower_logits, upper_logits = _linear_interval(
        model.readout_weight, model.readout_bias, count_lower, count_upper
    )
    competitors = tuple(index for index in range(model.n_classes) if index != selected_target)
    pairwise_lower_margins = np.array(
        [lower_logits[selected_target] - upper_logits[index] for index in competitors],
        dtype=np.float64,
    )
    certified_margin = float(np.min(pairwise_lower_margins))
    return IBPResult(
        method="independent_bin_ibp",
        domain_name="independent binary input box",
        target_class=selected_target,
        clean_logits=clean_logits,
        lower_logits=lower_logits,
        upper_logits=upper_logits,
        competitor_classes=competitors,
        pairwise_lower_margins=pairwise_lower_margins,
        certified_margin=certified_margin,
        certified=bool(certified_margin > strict_margin_guard),
        spike_count_lower=count_lower,
        spike_count_upper=count_upper,
        membrane_lower=tuple(membrane_lower),
        membrane_upper=tuple(membrane_upper),
        spike_lower=tuple(spike_lower),
        spike_upper=tuple(spike_upper),
    )


__all__ = [
    "AffineBounds",
    "AffineForm",
    "IBPError",
    "IBPResult",
    "event_transport_ibp",
    "independent_bin_ibp",
]
