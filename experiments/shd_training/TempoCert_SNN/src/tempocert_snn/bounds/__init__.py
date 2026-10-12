"""Sound scalable-bound references, checked against the Phase 0 oracle.

Phase 1B provides an event-linked product-simplex ET-IBP certificate and an
independent-bin IBP baseline.  The exact exhaustive oracle remains separate so
every future tightening can be falsified on tiny streams before it is trusted
on DVS data.
"""

from .et_ibp import IBPResult, event_transport_ibp, independent_bin_ibp
from .transport import TransportOuterRelaxation, build_transport_outer_relaxation

__all__ = [
    "IBPResult",
    "TransportOuterRelaxation",
    "build_transport_outer_relaxation",
    "event_transport_ibp",
    "independent_bin_ibp",
]
