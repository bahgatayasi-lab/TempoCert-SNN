# Phase 6A: related-work and contribution assessment

Review date: 2026-10-08. This is a targeted primary-source update, not a systematic review or a proof that no overlapping work exists. The broader keyword searches returned substantial irrelevant material; absence from those results is not evidence of novelty.

## Closest verified references

| Work | Verified scope | Consequence for TempoCert-SNN |
|---|---|---|
| Liang et al., NeurIPS 2022, *Toward Robust Spiking Neural Network Against Adversarial Perturbation* [1] | Introduces S-IBP and S-CROWN and robust training for SNNs, with boundaries for digital and spike inputs. | We cannot claim the first SNN certificate, first interval-based SNN method, or first certified SNN training. A faithful threat/dynamics alignment is needed for empirical comparisons. |
| Mukhoty et al., ICLR 2024, *Certified Adversarial Robustness for Rate Encoded Spiking Neural Networks* [2] | Connects Bernoulli rate encoding to randomized smoothing, with input l1 guarantees for a smoothed classifier and static-image experiments. | This differs from deterministic certification of an existing event train under count-preserving timestamp moves. Published percentages are not directly comparable across these threat sets and classifiers. |
| Yu et al., ICLR 2026, *Time Is All It Takes: Spike-Retiming Attacks on Event-Driven Spiking Neural Networks* [3] | Defines timing-only count/amplitude-preserving attacks with capacity constraints and B-infinity/B1/B0 budgets, and projected-in-the-loop optimization. | The timing-only threat itself is prior work. Its attacks are a relevant Phase 6C comparator after matching the supported binary B-infinity threat, dynamics, and preprocessing. |

## Candidate contribution, requiring further evidence

The defensible direction is a capacity-aware event-transport verifier combined with count/reset abstractions for the declared soft-reset LIF model, accompanied by an explicit numerical contract and an auditable training/evaluation pipeline. Neither dynamic programming, matching, interval propagation, nor the general idea of certified training is independently claimed as novel.

The specific combination, its relation to existing bound propagation, and any tightness/cost advantage need a broader prior-art review and aligned baseline evidence. A targeted comparison of three papers cannot settle priority. A provisional title is **TempoCert-SNN: Capacity-Aware Certification of Rate-Preserving Spike Retiming**. The original training-focused title can be reconsidered only if broader results support a substantive training contribution.

## Claim ledger after Phase 5S

- Supported within the pilot: reproducible evaluation of fixed models on the stated processed binary task; nontrivial count-box certificates under the declared exact-real semantics; a small descriptive certified gain for the tested LP objectives.
- Not supported: superiority or necessity of hidden-layer certificate gradients; statistical significance; full SHD performance; deployed GPU/float robustness; raw-event robustness; energy savings; first-ever certified SNN training.
- The readout-only LP arm masks hidden LP-loss gradients only. Hidden parameters still learn through classification loss. It is not a frozen-backbone experiment.
- Phase 5S's 64 shared examples across three models are not 192 independent observations. Its test subset remains closed to tuning.

## What Phase 6A compares

1. An outward-rounded raster-box recurrent IBP baseline.
2. Independent-event transport profiles with the same count/reset abstraction, dropping destination capacity.
3. The unchanged capacity-aware transport/count verifier.

All use the same exact-real dynamics, threat, target, guard, and exact Fraction readout support. These are **internal mathematical ablations**, not faithful implementations of the papers' S-IBP/S-CROWN or smoothing methods. Beating them does not establish superiority over the literature. Phase 6C still needs literature-aligned baselines or a precise explanation of incompatibility.

## References and inspected locations

[1] https://papers.nips.cc/paper_files/paper/2022/hash/42bc612558891859b1b8717051f2c7b0-Abstract-Conference.html
PDF: https://papers.neurips.cc/paper_files/paper/2022/file/42bc612558891859b1b8717051f2c7b0-Paper-Conference.pdf
Inspected: abstract and method/input-bound discussion.

[2] https://proceedings.iclr.cc/paper_files/paper/2024/hash/ca24eb48806df3af49e5ac59d8a46f67-Abstract-Conference.html
PDF: https://proceedings.iclr.cc/paper_files/paper/2024/file/ca24eb48806df3af49e5ac59d8a46f67-Paper-Conference.pdf
Inspected: abstract, Sections 3.1-3.3 and Theorems 1 and 5.

[3] https://proceedings.iclr.cc/paper_files/paper/2026/hash/3f2a9f41dd0cb07cd9b60c058c7b1682-Abstract-Conference.html
PDF: https://proceedings.iclr.cc/paper_files/paper/2026/file/3f2a9f41dd0cb07cd9b60c058c7b1682-Paper-Conference.pdf
Official code: https://github.com/yuyi-sd/Spike-Retiming-Attacks
Inspected: abstract, threat definition and capacity constraints, projected attack description. No external code is executed in Phase 6A.
