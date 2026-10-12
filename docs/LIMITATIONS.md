# Scope and limitations

1. The strongest positive results concern small, constructed, fixed networks under a restricted threat model. Scaling and end-to-end task robustness remain open.
2. The affine baseline is a limited fixed-slope adaptation motivated by S-CROWN, with dynamics aligned to this model. It is not a full reproduction, the new extension performs only bounded finite-grid coordinate search, and neither implementation can establish superiority over the complete published method.
3. The symbolic adapter is newly implemented. Its exact decisions and LP lower bounds answer related but different computational questions; runtime comparisons must retain startup and audit distinctions.
4. SHD training uses one common initialization, previously exposed development splits and a small certification panel. It has no official-test or independent training-seed evidence. All three SNN arms have zero nonzero-radius panel certificates.
5. Controls, proofs, implementation reviews and repeated executions were assisted by the same AI system. They are internal validation, not independent scientific replication.
6. The utility screen is a prespecified engineering decision rule. Passing it is not statistical significance, acceptance, or publication readiness.
7. The repository reproduces the experiments supporting the current manuscript. Historical exploratory phases 0–6 are indexed by hash, not all redistributed or revalidated here. Earlier notebooks can contain superseded protocols or broken upload cells. They are not substituted for the current self-contained entrypoints.
8. Original training environments differ from verification environments. Timings and floating-point training trajectories can vary. Exact arithmetic audits, fallback counts, solver completion and output differences must be retained.
