# Manuscript structure to draft in parallel

Working title: TempoCert-SNN: Capacity-Aware Certification of Rate-Preserving Spike Retiming. This is provisional, and novelty remains to be established.

1. Introduction: the difference between empirical resistance to timing attacks and per-input guarantees; precise candidate contribution and its current scope.
2. Related work: SNN interval/CROWN training; rate-encoding smoothing; temporal SMT/TTFS verification; rate-preserving retiming attacks. State incompatible threats and model conventions before numerical comparisons.
3. Threat and model: immutable event lines, preserved counts, capacity one, B-infinity windows, boundaries, delayed soft reset, count readout, exact-real parameter semantics and post-preprocessing scope.
4. Verification method: uncrossing, capacity-aware supports, count/reset abstraction, readout support, resource refusal and conditional soundness theorem. Explain lost temporal and cross-neuron correlations.
5. Training interface: distinguish a differentiable training surrogate from the sound evaluation certificate. Include the readout-gradient ablation and its negative evidence about joint-gradient necessity.
6. Experiments: exact synthetic checks; verifier ablations and cost; broader multiclass/dataset results when available; adaptive attacks and aligned controls; uncertainty. Report all prespecified failures and negative results. Do not organize the paper around internal phase letters.
7. Limitations and reproducibility: one-layer scope, numerical semantics, preprocessing, prior test exposure, dependent observations, computational limits, and unestablished deployment/energy claims.

Existing method/proof text can be drafted now. Keep placeholders for unresolved broad empirical claims and avoid writing an abstract that promises training superiority or first-ever timing certification.
