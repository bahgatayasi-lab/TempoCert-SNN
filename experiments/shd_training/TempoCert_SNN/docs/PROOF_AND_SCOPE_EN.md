# Phase 6A: conditional soundness argument and implementation audit

Status: a mathematical argument checked against the existing implementation; not a proof-assistant development or certification of an arbitrary deployed backend. The inherited verifier source is copied byte for byte. New comparators are separate modules.

## Certified object

A fixed binary event raster has horizon T and L immutable input lines. Each existing event stays on its line and moves by an integer displacement of at most epsilon, within the horizon. Each line/destination has capacity one. Counts are preserved per line. Simultaneous swaps are allowed. There are no insertions, deletions, amplitude changes, polarity changes, B0 budgets, or B1 budgets in this implementation.

The supported network has one hidden layer of H deterministic delayed soft-reset LIF neurons and a K-class count readout, K >= 2:

\[
u_t=\beta u_{t-1}+Wx_t+b-\theta s_{t-1},\quad
s_t=\mathbf1\{u_t\ge\theta\},\quad
z=V\sum_t s_t+c.
\]

Initial membrane and previous spike are zero; 0 <= beta <= 1 and theta > 0. All stored binary64 parameters denote their exact dyadic-rational real values. A target y is supplied explicitly. The certificate bounds every margin z_y-z_k over every legal retiming. A strictly positive lower margin guarantees a unique prediction y; certified accuracy additionally requires y to be the ground-truth label.

The real-data guarantee begins AFTER the fixed SHD preprocessing. Retiming raw events and then preprocessing is a different threat: binning, occupancy, and rank selection can change. No raw-input claim follows automatically.

## Lemma 1: sorted matching preserves the legal raster set

Sort source times on a line as a_i < a_j. The clipped interval endpoints l_i,r_i and l_j,r_j satisfy l_i <= l_j and r_i <= r_j. Suppose a feasible labelled assignment crosses, d_i > d_j. Then d_j >= l_j >= l_i and d_j < d_i <= r_i, so d_j is feasible for i. Likewise d_i > d_j >= l_j and d_i <= r_i <= r_j, so d_i is feasible for j. Swapping these assignments preserves distinct occupied slots. Repeatedly uncrossing yields a sorted matching with the same raster and every slot-dependent objective unchanged.

This is an exact representation for interchangeable unit events on one line with the same radius. It does not restrict the adversary to event-order preservation. Event-dependent amplitudes, costs tied to event identity, or nonmonotone windows require a new argument.

## Lemma 2: capacity-aware support

For slot costs c[d], let F_i(d) be the extremum of the sum for the first i events using slots up to d. The transition chooses between not using d and assigning event i to d after a prefix ending strictly before d:

\[
F_i(d)=\operatorname{ext}\{F_i(d-1),F_{i-1}(d-1)+c[d]\}.
\]

The second branch exists only when d is in event i's window; infeasible prefixes remain infinite sentinels. Induction on i,d and Lemma 1 establish exact extrema in real arithmetic. The implementation widens each finite addition, yielding enclosing extrema for interval slot costs. It does not round infeasible infinities into finite values.

Applying this to instantaneous occupancy and to discounted prefixes beta^(t-d) yields enclosing per-line drive and filtered-input intervals. Signed interval affine accumulation gives D_t = Wx_t+b and A_t = sum_{d<=t} beta^(t-d)(Wx_d+b). Each time support handles the complete event set, including events placed after t. Distinct supports may come from different schedules, so the resulting intervals can be loose.

## Lemma 3: reachable hidden trajectories remain represented

Define R_t = beta R_(t-1)+s_(t-1), so u_t = A_t-theta R_t. The count/reset algorithm keeps keys (accumulated count, previous spike), each with enclosing membrane and reset intervals. Initially the single state contains the zero trajectory.

Assume a legal trajectory is represented at t-1. Both the recurrent update and the unrolled expression enclose its membrane, so intersecting those two intervals retains it. The off branch is retained whenever the membrane could be strictly below theta; the on branch is retained whenever it could be at least theta. Closing the off interval at theta adds points but removes none. The necessary reset constraints are:

- off: R_t > (A_t-theta)/theta; using the lower endpoint and a closed inequality is an outer relaxation;
- on: R_t <= (A_t-theta)/theta; using the upper endpoint is an outer relaxation.

Both retain the actual branch. Hull merging inside a common discrete key retains the actual state. Induction therefore encloses every reachable count. Independent neurons lose common-input correlation, but this loss enlarges the abstraction and does not remove legal counts.

## Theorem: conditional margin soundness

Under the model/threat assumptions and numerical conditions below, each returned count interval contains every legal final hidden count. Minimizing each target-versus-competitor affine readout over their Cartesian product gives a lower bound. Taking the minimum over competitors remains a lower bound. Thus a completed query with lower margin greater than the positive guard certifies y against the stated retiming set.

Phase 6A computes the final count-box support with Python Fraction for all three methods, matching Phase 5S's exact readout-support policy. It also retains the inherited capacity verifier's outward-rounded readout value and checks that this is no larger than the exact box support. Fraction support removes only final readout rounding; it does not tighten the count enclosure.

## Numerical conditions and code correspondence

The argument assumes correctly rounded binary64 elementary operations, gradual underflow, correctly behaving nextafter, no unsafe fused/reassociated replacements, finite input parameters, and conservative handling of nonfinite intermediate values. Each addition, subtraction, multiplication, and positive division is widened outwards. Signed reductions are sequential, not unchecked BLAS sums. Multiplication by the known previous spike 0 or 1 is exact.

| Obligation | Implementation | Remaining qualification |
|---|---|---|
| Input and dynamics contract | events.py; models/lif.py | Only the declared single-layer dynamics |
| All legal rasters represented | ordered_support | Uniform clipped windows; unit events |
| Discounted and instantaneous drive enclosures | transport_profiles; linear | Correlation is relaxed |
| Reset, thresholds, counts | _count_envelope | Interval states may be conservative |
| Readout lower bound | polynomial_transport_bound; exact_box_margin | Positive guard, explicit target |
| Fail-closed behavior | resource_limit; numerical_failure | Inconclusive calls never certify |

A concrete existing regression fixture uses weights 0.1 and 0.2 and threshold float(0.1+0.2): a rounded simulator can spike while exact-real arithmetic does not. Consequently this theorem is NOT a guarantee for every PyTorch/GPU execution. The paper must explicitly certify the mathematical model, or separately enclose deployment arithmetic before claiming deployed inference robustness.

## Complexity qualification

For the original outward-rounded capacity verifier, unit-cost arithmetic work is O(E*T^2 + T*L*H + H*T^2 + K*H). Working memory, excluding stored model/input arrays, is O(T^2 + T*(L+H) + E + K). The K-dependent readout term is stated explicitly here; older fixed-class descriptions suppressed it. Exact Fraction finishing and exhaustive audit routines have their own bit-arithmetic costs and are not covered by a fixed-cost floating-point runtime claim.

Polynomial does not mean cheap for full-resolution sensors. The quadratic horizon cost, dense input/hidden operations, and abstraction looseness remain practical limitations. Resource estimates are not byte-memory guarantees. Scaling measurements use isolated workers and report whole-process peak RSS, including Python and NumPy.

## What this audit does not establish

Finite exhaustive checks validate the chosen tiny instances. Finite replays can expose an unsound bound but cannot prove global enclosure validity. Neither set of checks establishes novelty, generalization, trained 20-class SHD performance, a multilayer certificate, energy savings, superiority of joint certificate training, or journal acceptance.
