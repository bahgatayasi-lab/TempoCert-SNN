TempoCert-SNN: matched symbolic comparison

Open the standalone notebook in Google Colab and choose Runtime > Run all.
CPU is sufficient. No dataset download or uploaded ZIP is required: the verified
project is embedded in the notebook. Every run uses a fresh temporary directory.
The separate project ZIP is optional source/evidence access, not an upload input.

This is a newly implemented exact-real SMT adapter, not an unchanged reproduction
of any published verifier. It follows the symbolic-verification family discussed
in the companion baseline compatibility protocol. Original network, event domain,
delayed soft-reset dynamics, inclusive firing and count readout are matched.
Stored binary64 coefficients are interpreted as exact reals, not GPU rounding.

Budgets: validation 300 seconds; each SMT child 10 seconds including startup/build;
32 decision queries and 600 seconds overall. No optional margin optimization.
The unchanged LP producer retains its 704-call / 180-second protocol; audit is
separate. A parent imposes 185 seconds on the producer and 120 seconds on audit.
Budget failure is incomplete evidence, never a robustness certificate.

The six controls have different numerical contracts: five are trajectory controls;
the sixth checks that nonexact floating readout subtraction is rejected by the
LP premise and preserved as exact subtraction by the symbolic adapter.

All 32 cases were previously exposed. Runs are reproductions, not additional
independent samples. Exact decisions and relaxation lower bounds are different
outputs. Do not infer a published-method speedup, dataset superiority, stronger
training or Q1 readiness from this comparison. Validation is internal and finite.

The delivered executed notebook records LOCAL execution, not Google-hosted Colab.
Running it in Colab produces a new downloadable results ZIP and fresh timings.
All notebook notes, comments and outputs are English.

Primary attribution / context:
https://github.com/Soham-Banerjee/SMT-Encoding-for-Spiking-Neural-Network
https://github.com/brseong/SNN-Verification-Optimization
https://github.com/liangling76/certify_snn
https://github.com/BhaskarMukhoty/CertifiedSNN
https://ericpony.github.io/z3py-tutorial/guide-examples.htm

No author-code files from those repositories are bundled. The Verifier directory
contains our unchanged existing LP implementation and frozen input records.
