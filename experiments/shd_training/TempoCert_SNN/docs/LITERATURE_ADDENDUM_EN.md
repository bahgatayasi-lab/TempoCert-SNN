# Phase 6A literature addendum: temporal formal verification

Added during the fixed comparison run on 2026-10-08. This updates scientific positioning only; the frozen experimental configuration, inputs, source manifest, and comparison methods were not changed.

The broader search identified a closer prior-work line that must accompany the three-paper comparison in RELATED_WORK_AND_CLAIMS_EN.md.

| Primary source | Verified content | Implication for the proposed claim |
|---|---|---|
| Banerjee et al., VMCAI 2023, *SMT-Based Modeling and Verification of Spiking Neural Networks: A Case Study* [4] | SMT/Z3 modeling and an SNN verification/adversarial-analysis framework; the official abstract describes Iris and MNIST demonstrations. | General formal SNN verification is established prior work. The present exact oracle and proof argument cannot be presented as the first formal SNN verification. |
| Seong, Kim and Ko, 2024 preprint, *Towards Efficient Formal Verification of Spiking Neural Network* [5] | Temporal/TTFS encoding with one spike per input neuron, shifts constrained by a total-distance budget, and SMT/constraint-solving methods. | Timing-perturbation robustness verification is also prior work. We must not claim the first certificate or verifier for spike timing. |

The remaining candidate distinction is narrower: a polynomial outer certificate for multi-spike, capacity-constrained, per-event B-infinity retiming with delayed soft-reset dynamics and a count readout, plus its explicitly bounded numerical implementation. The source threat, neuron/reset convention, output semantics, budget, and algorithm must all be aligned before reporting a fair comparison. This is a candidate methodological distinction, not a confirmed novelty verdict.

A useful next baseline investigation is whether temporal SMT/constraint-solving can be adapted to a small common model/threat subset and compared with our exhaustive oracle and bounds. If its native TTFS assumptions do not cover this model, report the incompatibility precisely and distinguish an adaptation from a reproduction. Neither comparison of paper titles nor different task accuracy numbers resolves this issue.

This addendum strengthens the recommendation to retain a verification-centered working title and to avoid a generic claim of novel temporal certification. Literature verification and counterexample searches continue alongside Phase 6B; experimental success alone cannot establish priority.

[4] Official conference page and abstract:
https://popl23.sigplan.org/details/VMCAI-2023-papers/17/SMT-Based-Modeling-and-Verification-of-Spiking-Neural-Networks-A-Case-Study

[5] Primary preprint and full text; inspected Sections 3-4 and the stated perturbation/encoding definitions:
https://arxiv.org/abs/2408.10900
https://arxiv.org/html/2408.10900v1
