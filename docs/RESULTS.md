# Recorded outcomes

## Event-camera experiments

| Study | Evaluation set | Outcome |
|---|---|---|
| N-MNIST, full-width model | 50 recordings | The bounds improved on all 50 recordings. The verifier certified zero decisions. |
| DVS Gesture, original verifier | 33 windows | The verifier certified zero decisions. |
| DVS Gesture, separate two-stage classifier | 230 development clips from five performers | Under simultaneous one-bin retiming in 1.2 s windows, 15 correct decisions were proved robust for the primary checkpoint. Feasible retimings give an upper bound of 134. The matched invariant count classifier guarantees 156 correct decisions. |

The DVS Gesture comparison uses held-out development performers. The official test set was reserved. The [gesture summary](../evidence/gesture_summary.json) records the solver outcomes and the count-classifier result. The [evidence index](../evidence/README.md) identifies the original per-clip records.

## Constructed models

The verifier bounds the margin between the nominal winner and its rivals. Integer rounding is compared with continuous bounds computed from the same auxiliary information.

| Study | Models | Recorded certificate counts |
|---|---:|---|
| Factorial controls | 64 | A0/A1/A2/A3/A4 gave 16/38/45/45/45. The branching arms added no certificates. |
| Matched rounding pilot | 32 | B0/B1/B2 gave 11/11/15. |
| Internal generalization | 32 | R0/R1/R2 gave 7/7/9. |
| Fresh confirmation | 32 | Box/transport/R0/R1/R2 gave 5/6/10/10/13. |

The three 32-model cohorts are distinct. On fresh confirmation, exact enumeration found 27 robust and five vulnerable models across 4,353 schedules. The relaxation used 704 LP calls. Rounding reduced the mean gap to the exact margin by 29.41%.

On the internal generalization cohort, the symbolic adapter returned 25 UNSAT and seven SAT decisions. Fixed-slope box/transport and R2 certified 1/2/9 cases. In a separate slope-search comparison on the fresh confirmation cohort, fixed-slope transport, slope-searched transport and R2 certified 6/10/13 cases. The exhaustive audit of the selected bounds found zero invalid bounds after 4,536 candidate evaluations.

## Exploratory SHD diagnostic

The clean, adversarial and certificate-aware continuations from a common initialization had validation accuracies of 65.625%, 63.0% and 65.25% on 800 development examples. Training and validation speakers overlap. All three continuations certified zero of 20 panel examples at radius one. The count-cut cost study processed 19 of 20 cases, including four fallbacks, and returned zero certificates.
