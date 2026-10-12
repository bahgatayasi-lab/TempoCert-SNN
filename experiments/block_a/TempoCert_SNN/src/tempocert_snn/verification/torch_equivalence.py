"""Trace-level equivalence checks between the NumPy oracle and PyTorch model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tempocert_snn.models.lif import SoftResetLIFClassifier
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier


class TraceEquivalenceError(AssertionError):
    """Raised when PyTorch changes a value covered by the Phase 1A contract."""


@dataclass(frozen=True)
class TraceEquivalenceReport:
    """Numerical agreement for logits, counts, membranes, spikes, and argmax."""

    passed: bool
    max_logit_error: float
    max_spike_count_error: float
    max_membrane_error: float
    max_spike_error: float
    predicted_class_matches: bool
    atol: float
    rtol: float

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"{status}: logits={self.max_logit_error:.3e}, "
            f"counts={self.max_spike_count_error:.3e}, "
            f"membranes={self.max_membrane_error:.3e}, "
            f"spikes={self.max_spike_error:.3e}, "
            f"argmax_match={self.predicted_class_matches}"
        )


def _error_and_match(
    actual: torch.Tensor, expected: np.ndarray, atol: float, rtol: float
) -> tuple[float, bool]:
    expected_tensor = torch.as_tensor(
        expected,
        dtype=actual.dtype,
        device=actual.device,
    )
    if tuple(actual.shape) != tuple(expected_tensor.shape):
        return float("inf"), False
    difference = torch.abs(actual.detach() - expected_tensor)
    maximum = 0.0 if difference.numel() == 0 else float(difference.max().cpu().item())
    return maximum, bool(torch.allclose(actual.detach(), expected_tensor, atol=atol, rtol=rtol))


def compare_reference_trace(
    reference_model: SoftResetLIFClassifier,
    torch_model: TorchSoftResetLIFClassifier,
    dense_input: np.ndarray,
    *,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> TraceEquivalenceReport:
    """Compare all Phase 1A state variables for one fixed time-major input."""

    reference = reference_model.simulate(dense_input, trace=True)
    candidate = torch_model.simulate(
        torch.as_tensor(dense_input, dtype=torch.float64, device=torch_model.readout_weight.device),
        trace=True,
    )
    if reference.membranes is None or reference.spikes is None:
        raise TraceEquivalenceError("reference trace was not recorded")
    if candidate.membranes is None or candidate.spikes is None:
        raise TraceEquivalenceError("PyTorch trace was not recorded")
    if len(reference.membranes) != len(candidate.membranes):
        raise TraceEquivalenceError("the two models have different layer counts")

    logit_error, logits_match = _error_and_match(candidate.logits, reference.logits, atol, rtol)
    count_error, counts_match = _error_and_match(
        candidate.spike_counts, reference.spike_counts, atol, rtol
    )

    membrane_errors: list[float] = []
    membrane_matches: list[bool] = []
    spike_errors: list[float] = []
    spike_matches: list[bool] = []
    for numpy_membrane, torch_membrane, numpy_spike, torch_spike in zip(
        reference.membranes,
        candidate.membranes,
        reference.spikes,
        candidate.spikes,
        strict=True,
    ):
        membrane_error, membrane_match = _error_and_match(
            torch_membrane, numpy_membrane, atol, rtol
        )
        spike_error, spike_match = _error_and_match(torch_spike, numpy_spike, atol, rtol)
        membrane_errors.append(membrane_error)
        membrane_matches.append(membrane_match)
        spike_errors.append(spike_error)
        spike_matches.append(spike_match)

    argmax_matches = reference.predicted_class == candidate.predicted_class
    return TraceEquivalenceReport(
        passed=all(
            [
                logits_match,
                counts_match,
                all(membrane_matches),
                all(spike_matches),
                argmax_matches,
            ]
        ),
        max_logit_error=logit_error,
        max_spike_count_error=count_error,
        max_membrane_error=max(membrane_errors, default=0.0),
        max_spike_error=max(spike_errors, default=0.0),
        predicted_class_matches=argmax_matches,
        atol=atol,
        rtol=rtol,
    )


def assert_reference_trace_equivalence(
    reference_model: SoftResetLIFClassifier,
    torch_model: TorchSoftResetLIFClassifier,
    dense_input: np.ndarray,
    *,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> TraceEquivalenceReport:
    """Return an agreement report or fail loudly before certificate work begins."""

    report = compare_reference_trace(
        reference_model,
        torch_model,
        dense_input,
        atol=atol,
        rtol=rtol,
    )
    if not report.passed:
        raise TraceEquivalenceError(
            "PyTorch forward model does not match the frozen NumPy oracle: "
            + report.summary()
        )
    return report

