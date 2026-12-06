# Recorded outcomes

## Event-camera results in the Neural Networks submission

| Experiment | Evaluation set | Verified result |
|---|---|---|
| N-MNIST, full-width study | 50 recordings | The bounds improved on all 50 recordings. The verifier certified zero decisions. |
| DVS Gesture, original verifier | 33 windows | The verifier certified zero decisions. |
| DVS Gesture, separate two-stage classifier | 230 development clips from five performers | For simultaneous one-bin retiming in 1.2 s windows, 15 correct decisions were proved robust for the primary checkpoint. Feasible retimings give an upper bound of 134. The matched invariant count classifier guarantees 156 on the same clips. |

The official gesture test set was reserved. The [public evidence snapshot](https://github.com/bahgatayasi-lab/TempoCert-SNN/tree/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06) includes clip-level outputs, saved models, replay instructions and solver records.

## Constructed studies and exploratory SHD diagnostic

These values describe the supplied original runs. A local rerun of the same cases is a replay, not additional evidence.

| Study | Cases | Certificates | Interpretation |
|---|---:|---|---|
| Block A factorial | 64 | A0/A1/A2/A3/A4: 16/38/45/45/45 | Count cuts help; tested branching adds no certificates |
| Matched pilot | 32 | B0/B1/B2: 11/11/15 | Isolates integer rounding |
| Internal generalization | 32 | R0/R1/R2: 7/7/9 | Separate frozen constructed cohort |
| Symbolic comparison | same internal 32 | 25 UNSAT, 7 SAT | Exact decision adapter; not 32 new models |
| Limited affine comparison | same internal 32 | box/transport/R2: 1/2/9 | Fixed slopes; not full S-CROWN |
| Fresh confirmation | 32 | box/transport/R0/R1/R2: 5/6/10/10/13 | 27 exactly robust, 5 vulnerable; 4,353 schedules, 704 LP calls |
| SHD corrective training | 3 continuations, 20-example panel | 0/20 in every arm | Negative certified-training result; one common initialization |
| SHD count-cut cost | 19/20 processed | 0 certificates | Four fallback cases, one unprocessed; descriptive bound gains |

SHD validation accuracy is 65.625%, 63.0%, and 65.25% for clean, adversarial and certificate-aware continuation. These use 800 development validation examples, not the official test set. The count-linear and temporal-linear controls are different model classes.

The three 32-case LP cohorts are distinct from each other. The affine and symbolic comparisons reuse the internal cohort; fresh local and Colab runs reuse the fresh cohort. Do not pool these executions as independent samples.

The new `All_phases_detl(1).zip` attachment contains 197 file entries, including 59 result ZIPs. All 59 hashes match the previous historical ledger. Its other entries supply project archives, notes and notebooks; file count is not experiment count. See `provenance/attachment_review.json`.

A subsequent paired local sensitivity study on the same confirmation cohort obtains 6/10/13 certificates for fixed affine transport / slope-searched affine transport / R2. The 4,536 evaluations and exhaustive selected-bound audit complete with zero invalid bounds. This adds zero independent models. See `provenance/Optimized_Affine_Summary.json`.
