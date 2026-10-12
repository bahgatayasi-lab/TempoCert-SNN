# Numerical and threat-model contract

The verified model has one hidden layer of delayed subtractive-reset LIF neurons:

`u[t] = beta*u[t-1] + W*x[t] + b - theta*s[t-1]`, with `s[t] = 1[u[t] >= theta]`, zero initialization, `0 <= beta <= 1`, and `theta > 0`. The readout is based on spike counts.

Each input event stays on its original line and moves within a symmetric integer radius epsilon, clipped to the finite horizon. Per-line event counts are preserved. Binary cell capacity is one. No additional ordering constraint is imposed. The network coefficients stored as finite binary64 numbers are interpreted as exact real numbers.

The LP uses shared transport assignments. Continuous prefix-count bounds alone are redundant on the same uncut relaxation; sound ceil/floor operations exploit count integrality. Approximate dual solutions are corrected using rational arithmetic and residual box bounds. A timeout or fallback is not a certificate. Strictly positive certified margins are required for strict nominal-winner invariance.

This contract does not establish GPU floating-point deployment robustness, robustness to event deletion/addition, raw-spike changes before binning, deeper networks, other reset conventions, or label accuracy. See the proof records under `docs/proof/` and the evidence archive for the actual assumptions and conditional argument. Internal exact enumeration and tests are not a mechanized proof or external review.
