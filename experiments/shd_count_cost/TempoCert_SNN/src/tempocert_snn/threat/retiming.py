"""Exact discrete rate-preserving B-infinity retiming semantics.

The definition here intentionally matches a capacity-one event transport:
each source packet receives an integer shift in ``[-epsilon, epsilon]``;
its input line is fixed; target cells on the same line must be distinct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from numpy.typing import NDArray

from tempocert_snn.events import Event, EventStream


class RetimingError(ValueError):
    """Raised when a proposed retiming lies outside the locked threat model."""


class EnumerationLimitReached(RuntimeError):
    """Signals that a requested enumeration was intentionally not exhaustive."""


@dataclass(frozen=True)
class RetimingSchedule:
    """Per-event integer shifts in the canonical ``EventStream.events`` order."""

    shifts: tuple[int, ...]

    def destinations(self, stream: EventStream) -> tuple[tuple[int, int], ...]:
        """Return ``(line, time)`` destinations for this event ordering."""

        if len(self.shifts) != len(stream.events):
            raise RetimingError("schedule length does not match the number of source events")
        return tuple(
            (event.line, event.time + shift)
            for event, shift in zip(stream.events, self.shifts, strict=True)
        )


def allowed_shifts(event: Event, horizon: int, epsilon: int) -> tuple[int, ...]:
    """Return legal B-infinity shifts after exact boundary clipping."""

    if not isinstance(epsilon, int) or epsilon < 0:
        raise RetimingError("epsilon must be a non-negative integer")
    return tuple(
        shift
        for shift in range(-epsilon, epsilon + 1)
        if 0 <= event.time + shift < horizon
    )


def _validate_schedule(
    stream: EventStream, schedule: RetimingSchedule, epsilon: int
) -> tuple[tuple[int, int], ...]:
    destinations = schedule.destinations(stream)
    for event, shift, destination in zip(
        stream.events, schedule.shifts, destinations, strict=True
    ):
        if not isinstance(shift, int):
            raise RetimingError("all event shifts must be integers")
        if shift not in allowed_shifts(event, stream.horizon, epsilon):
            raise RetimingError(
                f"shift {shift} is illegal for event (line={event.line}, time={event.time})"
            )
        if destination[0] != event.line:
            raise RetimingError("retiming may not change the input line or polarity")
    if len(set(destinations)) != len(destinations):
        raise RetimingError("capacity-one violation: two packets target the same cell")
    return destinations


def is_legal_schedule(stream: EventStream, schedule: RetimingSchedule, epsilon: int) -> bool:
    """Return whether a schedule satisfies all B-infinity transport rules."""

    try:
        _validate_schedule(stream, schedule, epsilon)
    except RetimingError:
        return False
    return True


def is_legal_retimed_dense(
    stream: EventStream, candidate: NDArray[np.float64], epsilon: int
) -> bool:
    """Audit a binary candidate raster using a per-line bipartite matching test.

    Unlike ``is_legal_schedule``, this function accepts only an output tensor
    and reconstructs whether *some* identity-preserving B-infinity assignment
    exists.  It is therefore suitable for auditing a future attack output
    after its continuous optimization and strict projection steps.
    """

    if not isinstance(epsilon, int) or epsilon < 0:
        return False
    dense = np.asarray(candidate)
    if dense.shape != (stream.horizon, stream.n_lines):
        return False
    if not np.all(np.isfinite(dense)) or not np.all((dense == 0.0) | (dense == 1.0)):
        return False

    for line in range(stream.n_lines):
        source_times = [event.time for event in stream.events if event.line == line]
        destination_times = np.flatnonzero(dense[:, line] == 1.0).tolist()
        if len(source_times) != len(destination_times):
            return False

        # Standard augmenting-path matching.  It permits a destination that
        # was originally occupied when the original event is matched elsewhere.
        matched_source_for_destination = [-1] * len(destination_times)

        def augment(source_index: int, seen_destinations: set[int]) -> bool:
            source_time = source_times[source_index]
            for destination_index, destination_time in enumerate(destination_times):
                if destination_index in seen_destinations:
                    continue
                if abs(destination_time - source_time) > epsilon:
                    continue
                seen_destinations.add(destination_index)
                previous_source = matched_source_for_destination[destination_index]
                if previous_source == -1 or augment(previous_source, seen_destinations):
                    matched_source_for_destination[destination_index] = source_index
                    return True
            return False

        for source_index in range(len(source_times)):
            if not augment(source_index, set()):
                return False
    return True


def apply_schedule(
    stream: EventStream, schedule: RetimingSchedule, epsilon: int
) -> NDArray[np.float64]:
    """Materialize the binary retimed input tensor after validating its schedule."""

    destinations = _validate_schedule(stream, schedule, epsilon)
    dense = np.zeros((stream.horizon, stream.n_lines), dtype=np.float64)
    for line, time in destinations:
        dense[time, line] = 1.0
    return dense


def enumerate_legal_schedules(
    stream: EventStream, epsilon: int, max_schedules: int | None = None
) -> Iterator[RetimingSchedule]:
    """Generate every legal capacity-one B-infinity schedule exactly once.

    Events are assigned in canonical order.  Occupancy is checked only against
    previously assigned *destinations*, so simultaneous swaps are allowed when
    their final target cells are distinct.  ``max_schedules`` is an explicit
    debugging guard: reaching it raises ``EnumerationLimitReached`` rather
    than pretending that a truncated search is an exhaustive proof.
    """

    if not isinstance(epsilon, int) or epsilon < 0:
        raise RetimingError("epsilon must be a non-negative integer")
    if max_schedules is not None and (not isinstance(max_schedules, int) or max_schedules <= 0):
        raise RetimingError("max_schedules must be a positive integer or None")

    candidate_shifts = tuple(
        allowed_shifts(event, stream.horizon, epsilon) for event in stream.events
    )
    assigned: list[int] = [0] * len(stream.events)
    occupied: set[tuple[int, int]] = set()
    emitted = 0

    def recurse(event_index: int) -> Iterator[RetimingSchedule]:
        nonlocal emitted
        if event_index == len(stream.events):
            if max_schedules is not None and emitted >= max_schedules:
                raise EnumerationLimitReached(
                    f"enumeration stopped after {max_schedules} schedules; result is inconclusive"
                )
            emitted += 1
            yield RetimingSchedule(tuple(assigned))
            return

        event = stream.events[event_index]
        for shift in candidate_shifts[event_index]:
            destination = (event.line, event.time + shift)
            if destination in occupied:
                continue
            assigned[event_index] = shift
            occupied.add(destination)
            yield from recurse(event_index + 1)
            occupied.remove(destination)

    yield from recurse(0)
