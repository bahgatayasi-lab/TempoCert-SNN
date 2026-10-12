"""Canonical binary event-stream representation used by Phase 0.

The verifier works over *unit* packets on a discrete time grid.  Polarity is
represented by a separate input line; a stream may not contain two packets in
the same (time, line) cell.  This deliberately avoids silently changing the
capacity-one threat model when a data loader emits integer counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray


class EventStreamError(ValueError):
    """Raised when a stream is outside the Phase 0 binary-event contract."""


@dataclass(frozen=True, order=True)
class Event:
    """A unit event packet on one input line at one discrete time bin."""

    line: int
    time: int


@dataclass(frozen=True)
class EventStream:
    """A canonical capacity-one event stream of shape ``[time, input_line]``."""

    horizon: int
    n_lines: int
    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.horizon, int) or self.horizon <= 0:
            raise EventStreamError("horizon must be a positive integer")
        if not isinstance(self.n_lines, int) or self.n_lines <= 0:
            raise EventStreamError("n_lines must be a positive integer")

        canonical = tuple(sorted(self.events))
        for event in canonical:
            if not isinstance(event.line, int) or not 0 <= event.line < self.n_lines:
                raise EventStreamError(
                    f"event line {event.line!r} is outside [0, {self.n_lines})"
                )
            if not isinstance(event.time, int) or not 0 <= event.time < self.horizon:
                raise EventStreamError(
                    f"event time {event.time!r} is outside [0, {self.horizon})"
                )
        occupied = {(event.line, event.time) for event in canonical}
        if len(occupied) != len(canonical):
            raise EventStreamError(
                "Phase 0 requires capacity-one binary inputs; duplicate (line, time) "
                "packets must be resolved before certification."
            )
        object.__setattr__(self, "events", canonical)

    @classmethod
    def from_pairs(
        cls, horizon: int, n_lines: int, pairs: Iterable[tuple[int, int]]
    ) -> "EventStream":
        """Build a stream from ``(line, time)`` pairs."""

        return cls(horizon=horizon, n_lines=n_lines, events=tuple(Event(*pair) for pair in pairs))

    def to_dense(self) -> NDArray[np.float64]:
        """Return the binary tensor ``x[t, j]`` implied by the event list."""

        dense = np.zeros((self.horizon, self.n_lines), dtype=np.float64)
        for event in self.events:
            dense[event.time, event.line] = 1.0
        return dense
