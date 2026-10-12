"""TempoCert-SNN Phase 0–1C reference implementation.

The package combines an exact tiny-instance oracle, a NumPy ET-IBP reference,
and a PyTorch ET-IBP parity/training primitive.  It remains a correctness
anchor, not an exact scalable capacity-aware verifier or a finished ET-CROWN
training system.
"""

from .events import Event, EventStream
from .models.lif import LIFLayer, SoftResetLIFClassifier
from .verification.exhaustive import exhaustive_verify

__all__ = [
    "Event",
    "EventStream",
    "LIFLayer",
    "SoftResetLIFClassifier",
    "exhaustive_verify",
]
