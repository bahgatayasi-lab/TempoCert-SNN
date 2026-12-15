# Threat model and numerical assumptions

## Model and input

The original verifier supports one hidden layer of leaky integrate-and-fire neurons with delayed subtractive reset. The hidden update is `u[t] = beta*u[t-1] + W*x[t] + b - theta*s[t-1]`, with `s[t] = 1[u[t] >= theta]`, zero initial state, `0 <= beta <= 1` and `theta > 0`. The output layer reads spike counts.

Each event stays on its original input line. It may shift forward or backward by up to a specified integer number of bins within the observation window. At most one event may occupy a given line and bin. Each line's count is preserved. Event labels impose no further ordering constraint. This model applies to the binary raster after preprocessing.

## Meaning of a certificate

The LP uses shared event assignments across neurons. Rounding valid cumulative spike-count lower bounds up and upper bounds down retains all feasible spiking trajectories while potentially excluding fractional solutions. Approximate dual solutions are corrected using rational arithmetic and bounds on every residual coordinate.

A strictly positive certified margin against every rival proves that the target class remains the unique winner for every legal retiming. If that target is the true class, the result also proves robust correctness. A nonpositive lower bound alone leaves the case unresolved. A legal retiming that changes the predicted class demonstrates failure of invariance.

The proof treats the finite binary64 network coefficients as exact real numbers. Rounded GPU execution, changes to raw events before binning, event insertion or deletion, other reset rules and additional hidden layers require separate analyses. See the [soundness argument and code correspondence](proof/Soundness_Draft_EN.txt) and the [enclosure and objective checks](proof/Mathematical_Review_EN.txt). DVS Gesture’s [two-stage result](RESULTS.md) uses its own certificate.
