"""Exhaustive adversarial oracle for tiny Phase 0 event streams.

This module is deliberately not a scalable verifier.  It certifies a tiny
instance only by evaluating every legal discrete retiming, and it audits later
relaxed certificates for false-positive claims during development.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tempocert_snn.events import EventStream
from tempocert_snn.models.lif import SoftResetLIFClassifier
from tempocert_snn.threat.retiming import (
    EnumerationLimitReached,
    RetimingSchedule,
    apply_schedule,
    enumerate_legal_schedules,
)


class VerificationError(ValueError):
    """Raised when verification arguments are not meaningful."""


@dataclass(frozen=True)
class VerificationResult:
    """Exact minimum margin where enumeration finished, else an inconclusive prefix."""

    reference_class: int
    clean_logits: np.ndarray
    clean_margin: float
    exact_min_margin: float
    worst_schedule: RetimingSchedule | None
    worst_logits: np.ndarray | None
    schedules_evaluated: int
    exhaustive: bool
    strictly_robust: bool | None

    @property
    def has_counterexample(self) -> bool:
        """A non-positive exact margin is a label-change/tie counterexample."""

        return self.exhaustive and self.exact_min_margin <= 0.0


@dataclass(frozen=True)
class CertificateAudit:
    """Result of comparing a claimed lower margin with an exact oracle result."""

    claimed_lower_margin: float
    exact_min_margin: float
    verdict: str
    message: str

    @property
    def valid(self) -> bool:
        return self.verdict == "valid"


def class_margin(logits: np.ndarray, reference_class: int) -> float:
    """Return ``min_{k != y} logit_y - logit_k`` with strict-tie semantics."""

    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise VerificationError("logits must be a one-dimensional vector with at least two classes")
    if not isinstance(reference_class, int) or not 0 <= reference_class < values.size:
        raise VerificationError("reference_class is outside the logit vector")
    competitor_mask = np.ones(values.size, dtype=bool)
    competitor_mask[reference_class] = False
    return float(np.min(values[reference_class] - values[competitor_mask]))


def exhaustive_verify(
    model: SoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    reference_class: int | None = None,
    max_schedules: int | None = None,
) -> VerificationResult:
    """Compute the exact worst class margin over all legal retimings.

    ``max_schedules`` is useful only to test scaling behaviour.  If it cuts off
    search, ``exhaustive`` is false and ``strictly_robust`` is ``None``; callers
    must never treat the returned prefix as a certificate.
    """

    clean = model.simulate(stream.to_dense())
    chosen_reference = clean.predicted_class if reference_class is None else reference_class
    if not isinstance(chosen_reference, int) or not 0 <= chosen_reference < model.n_classes:
        raise VerificationError("reference_class is outside the model class range")

    best_margin = float("inf")
    best_schedule: RetimingSchedule | None = None
    best_logits: np.ndarray | None = None
    schedules_evaluated = 0
    exhaustive = True
    try:
        for schedule in enumerate_legal_schedules(stream, epsilon, max_schedules=max_schedules):
            logits = model.simulate(apply_schedule(stream, schedule, epsilon)).logits
            margin = class_margin(logits, chosen_reference)
            schedules_evaluated += 1
            if margin < best_margin:
                best_margin = margin
                best_schedule = schedule
                best_logits = logits
    except EnumerationLimitReached:
        exhaustive = False

    if schedules_evaluated == 0:
        raise VerificationError("no schedules were evaluated")
    clean_margin = class_margin(clean.logits, chosen_reference)
    return VerificationResult(
        reference_class=chosen_reference,
        clean_logits=clean.logits,
        clean_margin=clean_margin,
        exact_min_margin=float(best_margin),
        worst_schedule=best_schedule,
        worst_logits=best_logits,
        schedules_evaluated=schedules_evaluated,
        exhaustive=exhaustive,
        strictly_robust=(best_margin > 0.0) if exhaustive else None,
    )


def audit_claim(
    claimed_lower_margin: float, result: VerificationResult, atol: float = 1e-12
) -> CertificateAudit:
    """Audit a proposed certificate against an exact result without rounding it up."""

    if not result.exhaustive:
        return CertificateAudit(
            claimed_lower_margin=float(claimed_lower_margin),
            exact_min_margin=result.exact_min_margin,
            verdict="inconclusive",
            message="The oracle search was truncated, so no certificate claim can be audited.",
        )
    if not np.isfinite(claimed_lower_margin):
        raise VerificationError("claimed_lower_margin must be finite")
    if atol < 0.0:
        raise VerificationError("atol must be non-negative")
    if claimed_lower_margin <= result.exact_min_margin + atol:
        return CertificateAudit(
            claimed_lower_margin=float(claimed_lower_margin),
            exact_min_margin=result.exact_min_margin,
            verdict="valid",
            message="Claimed lower margin does not exceed the exact worst-case margin.",
        )
    return CertificateAudit(
        claimed_lower_margin=float(claimed_lower_margin),
        exact_min_margin=result.exact_min_margin,
        verdict="invalid",
        message="Claimed lower margin exceeds the exact worst-case margin.",
    )
