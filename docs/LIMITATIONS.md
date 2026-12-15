# Scope and limitations

## Which model is certified?

The original prefix-count verifier applies to a single hidden layer with delayed subtractive reset. It gives its strongest results on constructed networks. The DVS Gesture certificate uses a separate two-stage model and applies to simultaneous one-bin retiming in 1.2 s windows. The comparison covers 230 development clips from five performers. The official test set was reserved. The [threat model](THREAT_MODEL.md) gives the assumptions for the original verifier.

## Baselines and validation

The affine comparison adapts S-CROWN-inspired slopes to the verifier’s dynamics. A bounded grid search measures sensitivity to the slopes. A full evaluation of published S-CROWN under common threshold and reset semantics remains open. The matched symbolic adapter provides exact decisions, while the linear relaxation bounds margins. Runtime comparisons depend on whether setup and auditing time are included.

The SHD diagnostic uses one common initialization and overlapping training and validation speakers. All three continuations yielded zero nonzero-radius certificates on the 20-example panel. This exploratory result concerns the evaluated settings only.

The implementation and proof checks used AI assistance. The recorded reruns provide internal validation of the same inputs. The prespecified utility thresholds apply to the frozen cohorts. Replaying a cohort adds no independent samples. Training trajectories and solver completion can vary across environments, so comparisons should retain fallbacks and incomplete cases. The experiments include no hardware energy measurements.
