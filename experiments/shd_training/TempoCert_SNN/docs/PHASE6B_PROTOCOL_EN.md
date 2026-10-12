# Phase 6B: fixed multiclass feasibility protocol

This is the first bounded 20-class feasibility run, not the full Phase 6B benchmark and not a final test. Configuration and source hashes are frozen before real-data execution. Do not change a threshold or retry a seed after inspecting its result. An interrupted run can be repeated for an infrastructure failure, with both attempts retained and disclosed.

## Data and exposure

Use only the checksum-pinned official SHD training archive (8,156 recordings). Official source: https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/ ; checksum list checked 2026-10-09: https://zenkelab.org/datasets/md5sums.txt . Cite Cramer, Stradmann, Schemmel and Zenke, TNNLS 33, 2744–2757 (2022), DOI 10.1109/TNNLS.2020.3044364. Data license: CC BY 4.0.

All 20 labels remain distinct. Within each class, SHA256 ranking with seed 64001 assigns 40 recordings to validation; all remaining recordings train the models (800 validation, 7,356 training). Rank those validation indices with seed 64003 to select one per class for a 20-example certificate panel. Selection uses IDs and labels, never model outputs, event counts, or certificate outcomes. Splits and speaker IDs are recorded before fitting. This is not a speaker-disjoint split and not a fresh holdout: earlier development exposure is possible. Known exposure to 144 official-test IDs remains documented in inputs/exposure_history.json. No official-test file is downloaded or opened here.

## Frozen representation and threat

Keep spikes in [0, 1.4) seconds. Map 700 channels to 32 contiguous bands using floor(channel*32/700), and time to 128 bins using floor(time*128/1.4). Merge collisions within each band/bin into one occupied event. The exceptional floating-point upper-bin rounding case is clipped to bin 127. Record out-of-window and merged spikes separately for every example. Retain variable occupied-event counts, empty streams, and missing bands. Do not thin to 16 events per band and do not discard difficult examples. Any malformed source record stops preparation and is logged.

This is a transformed SHD task, not an unmodified 700-channel SHD benchmark. The certificate acts AFTER this transformation: preserve band and occupied-event count, shift each occupied event by at most epsilon bins, clip allowed destinations to the fixed horizon, and enforce capacity one per band/bin. Radii 0, 1, 2 correspond to 0, 10.9375, 21.875 ms on this processed raster. This does not certify arbitrary raw-spike perturbations through the preprocessing map.

## One fit and two controls

A single clean, one-hidden-layer SNN has 32 inputs, 64 LIF units, 20 outputs, beta=0.875 and theta=1. Delayed soft reset and inclusive threshold match the frozen verifier model. Hidden and readout parameters learn with cross-entropy, a fast-sigmoid surrogate derivative, and full reset gradients. No certificate loss is used at this feasibility gate. There is one initialization (64007), one shuffle seed (64009), 20 epochs, batch size 128, Adam learning rate 0.001, weight decay 0.0001, and gradient clipping at 5. The final epoch is fixed; no best-validation selection occurs.

Fit count-linear and temporal-linear controls on the same training examples, labels, batch order and epochs. Their Adam learning rate is 0.01. Count features sum all 128 bins per band and divide by 128; temporal features sum nonoverlapping eight-bin blocks and divide by eight. Exported coefficients fold in these power-of-two divisors exactly. These are specified simple controls, not claims of optimally tuned baselines. They have fewer recurrent computations than the SNN; identical epochs do not mean identical compute.

Training uses available Colab PyTorch, records its version/device, disables TF32, requests deterministic operations, and uses float32. Local engineering validation used Torch 2.11.0+cpu. NumPy 2.1.3 and h5py 3.15.1 are pinned. An environment change may change the fitted model; the source, model hashes and numerical audit must be retained. There is no promise of bitwise training equality across devices. Each epoch checkpoint and its losses are preserved in the logs; only the last checkpoint is retained as a binary model file.

## Evaluation, cost and stopping

Compute nominal exact-real predictions for all 800 validation examples using integer dyadic arithmetic and all 19 competing classes. Report per-class recall, number of predicted classes, and overall accuracy. Compare nominal exact predictions/counts with the float32 forward results and report disagreements without silently replacing the exact-real evaluation target.

For the fixed 20-example panel at each radius, compare raster IBP, independent-event transport, capacity-aware transport, exact count-linear robustness and exact temporal-linear robustness: 300 planned calls, including 60 capacity calls. The three SNN methods share the same frozen SNN. The two transport methods share the count/reset abstraction; their difference isolates destination capacity. The raster comparison also changes the count/reset abstraction. The count model is invariant to this count-preserving threat and is an important control, not evidence of temporal reasoning.

Each worker has a 60-second deadline and 2 GiB address-space limit, including its interpreter. The verification loop has a 30-minute global budget. Work ceilings are 150 million support cells and 10 million count cells. Failures and calls not reached within the budget remain uncertified and in all denominators. The training loop has a 40-minute budget; an incomplete 20-epoch fit skips certificates and fails the gate. Notebook subprocess deadlines also bound stalled preparation, training/export, evaluation and audit, and always permit downloading available logs. These are upper limits, not predicted runtimes. Training can use a GPU; proof workers use CPU. Report actual measured time and process memory without energy claims.

Predeclared planning gates, all required:

- Complete all 20 training epochs.
- Exact-real SNN validation accuracy at least 20% (balanced chance is 5%).
- Predict at least 10 distinct classes on validation.
- Complete at least 95% of the 60 capacity calls.
- Certify at least one correctly classified panel example at epsilon=1.
- Pass the separate arithmetic/result audit before expanding work.

These modest thresholds only decide whether broader experimentation is worth planning. They do not establish strong performance, SNN superiority, significance, adequate statistical power, novelty, or publication readiness. The panel is deliberately small, and a zero-certified outcome does not prove lack of true robustness. No broader run launches automatically. A failure requires examining representation, learning, looseness or cost with the failed result preserved.

## Numerical scope and audit

Frozen float values are interpreted as exact real numbers in the model being certified. LIF recurrence uses integer dyadic arithmetic for nominal evaluation; independent Fraction simulation checks both ends of the certificate panel. Synthetic tests span 2, 3, 5 and 20 classes, all targets, threshold equality and tie handling. Lowest class index wins nominal ties; strict positive guarded margins are required for every certificate. Linear worst-case margins are minimized over all competitors with exact integer capacitated matching.

The audit recomputes nominal predictions, split identities, linear minima, count-box readout margins and aggregates, and checks nominal, earliest, latest and three sampled legal replays. Sampling is a diagnostic, not an adaptive attack evaluation. Replay audits do not prove a universal theorem. Exact-real certificates do not automatically cover float32, float64 or GPU rounding in deployment. Prior Phase 6A proof/scope and literature documents are retained with their original phase labels.

## Remaining work

If this gate passes, freeze a broader Phase 6B comparison with independent initializations, training-method ablations and a second dataset subject to measured cost. Phase 6C then needs adaptive retiming attacks, literature-aligned verification comparisons, radius/uncertainty/cost analysis and a final exposure-aware evaluation plan. There are two main work packages remaining after 6A (6B and 6C), but their exact experiment count cannot responsibly be fixed before feasibility results. Methods and limitations can be drafted now; final empirical claims must wait.
