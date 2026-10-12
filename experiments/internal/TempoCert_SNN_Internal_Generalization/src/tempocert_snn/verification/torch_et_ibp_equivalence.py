"""Parity checks for the Phase 1B NumPy and Phase 1C PyTorch ET-IBP bounds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tempocert_snn.bounds.et_ibp import event_transport_ibp
from tempocert_snn.bounds.torch_et_ibp import torch_event_transport_ibp
from tempocert_snn.events import EventStream
from tempocert_snn.models.lif import SoftResetLIFClassifier
from tempocert_snn.models.torch_lif import TorchSoftResetLIFClassifier


class BoundEquivalenceError(AssertionError):
    """Raised when PyTorch interval ET-IBP changes the Phase 1B bound contract."""


@dataclass(frozen=True)
class BoundEquivalenceReport:
    """Numerical agreement report for all certificate-relevant bound outputs."""

    passed: bool
    max_logit_endpoint_error: float
    max_pairwise_margin_error: float
    max_spike_count_error: float
    max_membrane_trace_error: float
    max_spike_trace_error: float
    discrete_fields_match: bool
    atol: float
    rtol: float

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"{status}: logit_endpoints={self.max_logit_endpoint_error:.3e}, "
            f"pairwise={self.max_pairwise_margin_error:.3e}, "
            f"counts={self.max_spike_count_error:.3e}, "
            f"membranes={self.max_membrane_trace_error:.3e}, "
            f"spikes={self.max_spike_trace_error:.3e}, "
            f"discrete_match={self.discrete_fields_match}"
        )


def _error_and_match(
    actual: torch.Tensor, expected: np.ndarray, atol: float, rtol: float
) -> tuple[float, bool]:
    actual_array = actual.detach().cpu().numpy()
    expected_array = np.asarray(expected, dtype=actual_array.dtype)
    if actual_array.shape != expected_array.shape:
        return float("inf"), False
    if actual_array.size == 0:
        return 0.0, True
    maximum = float(np.max(np.abs(actual_array - expected_array)))
    return maximum, bool(np.allclose(actual_array, expected_array, atol=atol, rtol=rtol))


def compare_numpy_and_torch_et_ibp(
    reference_model: SoftResetLIFClassifier,
    torch_model: TorchSoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None = None,
    *,
    strict_margin_guard: float = 1e-12,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> BoundEquivalenceReport:
    """Compare Phase 1B with Phase 1C ``interval`` mode on one stream."""

    expected = event_transport_ibp(
        reference_model,
        stream,
        epsilon,
        target_class=target_class,
        strict_margin_guard=strict_margin_guard,
    )
    actual = torch_event_transport_ibp(
        torch_model,
        stream,
        epsilon,
        target_class=target_class,
        threshold_relaxation="interval",
        strict_margin_guard=strict_margin_guard,
    )
    lower_logit_error, lower_logit_match = _error_and_match(
        actual.lower_logits, expected.lower_logits, atol, rtol
    )
    upper_logit_error, upper_logit_match = _error_and_match(
        actual.upper_logits, expected.upper_logits, atol, rtol
    )
    clean_logit_error, clean_logit_match = _error_and_match(
        actual.clean_logits, expected.clean_logits, atol, rtol
    )
    pairwise_error, pairwise_match = _error_and_match(
        actual.pairwise_lower_margins, expected.pairwise_lower_margins, atol, rtol
    )
    lower_count_error, lower_count_match = _error_and_match(
        actual.spike_count_lower, expected.spike_count_lower, atol, rtol
    )
    upper_count_error, upper_count_match = _error_and_match(
        actual.spike_count_upper, expected.spike_count_upper, atol, rtol
    )

    membrane_errors: list[float] = []
    membrane_matches: list[bool] = []
    spike_errors: list[float] = []
    spike_matches: list[bool] = []
    if len(actual.membrane_lower) != len(expected.membrane_lower):
        membrane_errors.append(float("inf"))
        membrane_matches.append(False)
    else:
        for actual_lower, actual_upper, expected_lower, expected_upper in zip(
            actual.membrane_lower,
            actual.membrane_upper,
            expected.membrane_lower,
            expected.membrane_upper,
            strict=True,
        ):
            lower_error, lower_match = _error_and_match(actual_lower, expected_lower, atol, rtol)
            upper_error, upper_match = _error_and_match(actual_upper, expected_upper, atol, rtol)
            membrane_errors.extend((lower_error, upper_error))
            membrane_matches.extend((lower_match, upper_match))
    if len(actual.spike_lower) != len(expected.spike_lower):
        spike_errors.append(float("inf"))
        spike_matches.append(False)
    else:
        for actual_lower, actual_upper, expected_lower, expected_upper in zip(
            actual.spike_lower,
            actual.spike_upper,
            expected.spike_lower,
            expected.spike_upper,
            strict=True,
        ):
            lower_error, lower_match = _error_and_match(actual_lower, expected_lower, atol, rtol)
            upper_error, upper_match = _error_and_match(actual_upper, expected_upper, atol, rtol)
            spike_errors.extend((lower_error, upper_error))
            spike_matches.extend((lower_match, upper_match))

    margin_error, margin_match = _error_and_match(
        actual.certified_margin.reshape(1),
        np.asarray([expected.certified_margin], dtype=np.float64),
        atol,
        rtol,
    )
    discrete_fields_match = (
        actual.target_class == expected.target_class
        and actual.competitor_classes == expected.competitor_classes
        and actual.certified == expected.certified
    )
    return BoundEquivalenceReport(
        passed=all(
            (
                lower_logit_match,
                upper_logit_match,
                clean_logit_match,
                pairwise_match,
                lower_count_match,
                upper_count_match,
                margin_match,
                all(membrane_matches),
                all(spike_matches),
                discrete_fields_match,
            )
        ),
        max_logit_endpoint_error=max(lower_logit_error, upper_logit_error, clean_logit_error),
        max_pairwise_margin_error=max(pairwise_error, margin_error),
        max_spike_count_error=max(lower_count_error, upper_count_error),
        max_membrane_trace_error=max(membrane_errors, default=0.0),
        max_spike_trace_error=max(spike_errors, default=0.0),
        discrete_fields_match=discrete_fields_match,
        atol=atol,
        rtol=rtol,
    )


def assert_numpy_and_torch_et_ibp_equivalence(
    reference_model: SoftResetLIFClassifier,
    torch_model: TorchSoftResetLIFClassifier,
    stream: EventStream,
    epsilon: int,
    target_class: int | None = None,
    *,
    strict_margin_guard: float = 1e-12,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> BoundEquivalenceReport:
    """Return the Phase 1C parity report or raise with a compact diagnosis."""

    report = compare_numpy_and_torch_et_ibp(
        reference_model,
        torch_model,
        stream,
        epsilon,
        target_class=target_class,
        strict_margin_guard=strict_margin_guard,
        atol=atol,
        rtol=rtol,
    )
    if not report.passed:
        raise BoundEquivalenceError(
            "PyTorch interval ET-IBP does not match the Phase 1B NumPy reference: "
            + report.summary()
        )
    return report


__all__ = [
    "BoundEquivalenceError",
    "BoundEquivalenceReport",
    "assert_numpy_and_torch_et_ibp_equivalence",
    "compare_numpy_and_torch_et_ibp",
]
