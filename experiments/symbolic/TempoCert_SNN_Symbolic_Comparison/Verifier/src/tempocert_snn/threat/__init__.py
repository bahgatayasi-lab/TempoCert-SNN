"""Threat-model primitives for capacity-preserving spike retiming."""

from .retiming import (
    EnumerationLimitReached,
    RetimingSchedule,
    apply_schedule,
    enumerate_legal_schedules,
    is_legal_retimed_dense,
    is_legal_schedule,
)

__all__ = [
    "EnumerationLimitReached",
    "RetimingSchedule",
    "apply_schedule",
    "enumerate_legal_schedules",
    "is_legal_retimed_dense",
    "is_legal_schedule",
]
