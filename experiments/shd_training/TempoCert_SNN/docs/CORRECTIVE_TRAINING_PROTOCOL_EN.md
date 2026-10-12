# Phase 6B corrective training: a bounded paired comparison

This continues Phase 6B. It does not open Phase 6C or launch a multi-seed grid. The previous clean SNN reached 62% validation accuracy but zero nonzero-radius certificates on the 20-example panel. A bounded diagnostic found exact-verified one-bin counterexamples for 12 of its 14 initially correct panel examples. All of those findings remain retained.

## Fixed inputs and comparison

Three arms start from the SAME audited Phase 6B clean SNN parameter JSON. Adam state is reset identically. The network remains 32 inputs, 64 delayed-soft-reset LIF units, 20 classes, beta 0.875 and threshold 1. Its architecture and preprocessing are unchanged. Count-linear and temporal-linear controls retain their original parameters and matched-cohort results.

All three arms see the same 7,356 training examples, fixed minibatch order and five additional epochs (290 updates, batch size 128). The final epoch is fixed. No validation checkpoint selection, hyperparameter sweep, new initialization or official-test evaluation occurs.

1. **Clean continuation:** ordinary cross-entropy. This controls for the effect of extra training.
2. **Timing-adversarial continuation:** half nominal cross-entropy on the full minibatch plus half adversarial cross-entropy on its first 32 examples. Attack selection keeps the worst loss among identity and candidate schedules. There are two starts (identity and a seeded random legal schedule), one surrogate-gradient projection from each start, and capacity/window legality checks. Selection is detached from the parameter gradient. This is a specified heuristic, not an exact inner maximization or a reproduction of a named published attack.
3. **Certificate-aware continuation:** nominal cross-entropy on the full minibatch; every fourth update adds a local LP-envelope gradient on one predetermined training example. There are 73 such updates plus one training-only calibration LP. The certificate examples cycle through all 20 labels and SHA256-ranked training indices, independently of model outcomes. Other updates use only nominal cross-entropy.

The arms have matched ordinary data exposure and optimizer update counts. They do NOT have matched robustness-example exposure or computational work. Actual timings and exposure counts are saved. The adversarial arm sees 9,280 attacked training-example slots; the certificate-aware arm uses 73 gradient examples and one calibration LP. These slots are not independent recordings or independent statistical replications.

## Certificate-aware objective and numerical contract

For a selected example, form event-assignment variables with one destination per event, capacity at most one per band/bin, and radius-one time windows. Add the one-layer LIF recurrence and a convex relaxation of threshold events over fixed local membrane envelopes. The envelopes enclose a hidden-weight/bias box of radius 0.005 around the current parameters. Choose one competitor by the worst count-box margin among all 19 competing classes, and solve the selected pair's LP with HiGHS interior point. Selection of one pair makes this a targeted training surrogate, not an optimization of all 19 LP minima simultaneously.

The loss is softplus of the negative LP margin. Gradients use stopped optimal primal/dual solutions and fixed envelopes, including hidden-layer and readout derivatives. This is the local fixed-envelope derivative; it does not differentiate the process that constructed or selected the envelope. Finite-difference tests check this derivative under that contract. Ordinary floating-point solver values and tolerances are optimization diagnostics, NEVER certificate claims. Nonoptimal solutions, excessive residuals or solver timeouts fail the arm explicitly; there is no silent substitution.

The coefficient is fixed before training updates using training data only: compute a clean gradient on the first 20 class-balanced certificate IDs and the LP-loss gradient on the first certificate ID. Set scale = min(10, clean-gradient norm / LP-gradient norm). Zero or nonfinite gradient norms fail calibration. The coefficient is not retuned after validation. This makes the scheduled LP contribution initially comparable in norm to the calibration clean gradient; it does not imply equally sized contributions at every later step.

All arms use Adam learning rate 0.0005, weight decay 0.0001 and global gradient clipping at 5. Every hidden-parameter update is projected to at most 0.004 from its previous value, inside the LP's 0.005 local box; beta and theta remain fixed. CE/attack training uses float32 on the available device. The LP operates on a CPU float64 copy of the current stored parameters and returns gradients for the same parameters. The final sound evaluation uses the unchanged outward-rounded capacity verifier plus exact Fraction readout support. Training solver convergence is not a deployment or real-arithmetic certificate.

## Development exposure and preprocessing

Reuse the exact SHA256-pinned official SHD training source, preprocessing, split and panel from Phase 6B. Preparation must reproduce the original split and validation rasters. Validation data may be loaded for this integrity comparison but never enter a training loss. All optimization and calibration IDs are checked against the training split. The 800 validation examples and 20 panel examples are previously exposed development data, not a new holdout. The 144 known exposed official-test IDs remain disclosed. No official-test source is downloaded or opened.

The guarantee still concerns a raster of 32 bands, 128 bins and a 1.4-second window after collision merging. Radius one is 10.9375 ms on that raster. It preserves occupied-event count per band and capacity one. It is not a raw-spike guarantee. The large amount of preprocessing collision merging remains a limitation.

## Evaluation and stopping

Each completed arm receives exact-real nominal evaluation on all 800 validation examples and capacity certificates for all 20 panel examples at radii zero and one: 40 calls per arm, 120 planned calls total. The previous raster/transport ablation and radius-two outcomes remain historical evidence; they are not rerun for this bounded training decision.

Each arm also receives the same stronger post-hoc diagnostic used in the review: six deterministic starts, eight projected gradient updates per start, and exact-real replay of every candidate. Attacks use the existing panel seed and do not affect fitting or checkpoint selection. Independently replay every retained counterexample with Fraction arithmetic. Attack survival is not certified robustness. An incomplete attack cannot pass the planning gate.

Training is capped at 20 minutes per arm. Each LP solve has a 30-second limit. Certificate evaluation is capped at 15 minutes per arm, 60 seconds and 2 GiB per worker. Adaptive attacks have a three-minute cap per arm. These are resource ceilings, NOT predicted durations. A failed or interrupted arm is retained as incomplete and cannot pass; completed arms still retain their results. A failure does not permit selecting another seed or a different checkpoint under this protocol.

After a separate audit passes, an adversarial or certificate-aware arm qualifies for broader planning only if ALL conditions hold:

- All three training arms complete the fixed budget.
- Its exact-real validation accuracy is at least 57% and no more than five percentage points below clean continuation.
- It predicts at least 10 classes.
- At least 95% of its capacity calls complete.
- It certifies at least two correct panel examples at radius one AND more than clean continuation.
- The fixed adaptive attack completes, with at least eight of the 20 panel examples initially correct and surviving the sampled attack pool.

These are predeclared engineering/research planning thresholds, not tests of significance or Q1 publication requirements. The small panel and shared initialization do not establish general superiority. Report both robust-training arms regardless of outcome. No larger experiment launches automatically. The original gate remains failed; this is a new corrective comparison, not a relabeling of that result.

## Verification and remaining scope

New tests cover exact tiny multiclass LP enclosure, fixed-envelope finite-difference derivatives, legal retiming projection, adversarial candidate selection, and invalid requests. Inherited multiclass oracle and outward-bound tests remain. A synthetic 20-class end-to-end fixture checks all three training arms, 120 verifier calls, result aggregation and the audit. This is engineering validation only; the full SHD corrective training has NOT been run locally.

A runtime probe used an already exposed development example only to check solver feasibility, with no optimizer update. The inherited dual-simplex choice reached a 30-second deadline; interior point completed the same full-size probe in about 3.4 seconds locally. This informed the fixed solver implementation, not a model or checkpoint selection, and is not a promised per-example runtime.

Remaining work after a useful result would include independent initializations, stronger controls/ablations, another dataset, and Phase 6C's aligned literature baselines, attacks, uncertainty and final exposure-aware evaluation. No claim of universal novelty, statistical significance, hardware energy savings or Q1 readiness is made here.
