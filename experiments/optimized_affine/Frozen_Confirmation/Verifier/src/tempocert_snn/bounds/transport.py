"""Event-linked transport-domain representation for later ET-IBP/ET-CROWN.

The separable product of per-event simplexes is a *sound outer relaxation* of
legal schedules.  It is not a physically exact schedule set: it allows
fractional packet splitting and does not impose destination capacity.  Those
constraints are recorded here so a future conflict-aware matching tightening
can use them rather than losing the distinction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tempocert_snn.events import EventStream
from tempocert_snn.threat.retiming import allowed_shifts


@dataclass(frozen=True)
class TransportOuterRelaxation:
    """Candidate destinations for every source event in canonical event order."""

    candidate_mask: NDArray[np.bool_]
    source_lines: tuple[int, ...]
    source_times: tuple[int, ...]
    epsilon: int

    @property
    def n_events(self) -> int:
        return len(self.source_lines)

    @property
    def horizon(self) -> int:
        return int(self.candidate_mask.shape[1])

    def minimize_affine(self, coefficients: NDArray[np.float64], bias: NDArray[np.float64]) -> NDArray[np.float64]:
        """Minimize affine forms over the product of event transport simplexes.

        ``coefficients`` has shape ``[..., n_events, horizon]`` and represents
        ``bias + sum_{e,t} coefficients[..., e, t] * p[e, t]``.  Each event
        independently chooses one valid destination, so the minimization is
        exactly ``bias + sum_e min_{t in D_e}`` for this capacity-dropped outer
        transport domain.
        """

        values = np.asarray(coefficients, dtype=np.float64)
        constants = np.asarray(bias, dtype=np.float64)
        if values.ndim < 2 or values.shape[-2:] != self.candidate_mask.shape:
            raise ValueError(
                "coefficients must have trailing shape [n_events, horizon] matching the domain"
            )
        prefix_shape = values.shape[:-2]
        if constants.shape != prefix_shape:
            raise ValueError("bias must have the same leading shape as coefficients")
        mask = self.candidate_mask.reshape((1,) * len(prefix_shape) + self.candidate_mask.shape)
        masked = np.where(mask, values, np.inf)
        return constants + np.min(masked, axis=-1).sum(axis=-1)

    def maximize_affine(self, coefficients: NDArray[np.float64], bias: NDArray[np.float64]) -> NDArray[np.float64]:
        """Maximize affine forms over the product of event transport simplexes."""

        values = np.asarray(coefficients, dtype=np.float64)
        constants = np.asarray(bias, dtype=np.float64)
        if values.ndim < 2 or values.shape[-2:] != self.candidate_mask.shape:
            raise ValueError(
                "coefficients must have trailing shape [n_events, horizon] matching the domain"
            )
        prefix_shape = values.shape[:-2]
        if constants.shape != prefix_shape:
            raise ValueError("bias must have the same leading shape as coefficients")
        mask = self.candidate_mask.reshape((1,) * len(prefix_shape) + self.candidate_mask.shape)
        masked = np.where(mask, values, -np.inf)
        return constants + np.max(masked, axis=-1).sum(axis=-1)


def build_transport_outer_relaxation(
    stream: EventStream, epsilon: int
) -> TransportOuterRelaxation:
    """Build the support of the separable per-event transport simplexes.

    Row ``e`` of ``candidate_mask`` marks time destinations in
    ``D_e = {tau_e + delta : |delta| <= epsilon, 0 <= tau_e + delta < T}``.
    Legal capacity-one schedules are a subset of the resulting product domain.
    """

    mask = np.zeros((len(stream.events), stream.horizon), dtype=bool)
    for index, event in enumerate(stream.events):
        for shift in allowed_shifts(event, stream.horizon, epsilon):
            mask[index, event.time + shift] = True
    return TransportOuterRelaxation(
        candidate_mask=mask,
        source_lines=tuple(event.line for event in stream.events),
        source_times=tuple(event.time for event in stream.events),
        epsilon=epsilon,
    )
